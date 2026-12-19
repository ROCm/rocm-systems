# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Resolution, ABI validation and slimming of ``librccl_device.bc``.

Three jobs, in order:

1. **Find** the bitcode. ``$RCCL_DEVICE_BC`` wins; then ``$RCCL_HOME``, then
   ``$ROCM_PATH``, each under ``lib`` (build tree) and ``lib/rccl`` (install
   tree). The device code is per architecture, so under each of these
   ``librccl_device.<chip>.bc`` for the kernel's target chip is preferred over
   plain ``librccl_device.bc``. There is no wheel fallback -- unlike NVIDIA's
   ``nvidia-nccl-cu12``, no ROCm wheel ships ``librccl_device.bc``, because
   ``EMIT_LLVM_IR`` is OFF by default and the artifact must be built from
   source.

2. **Check the code object version and target** of both sides before
   anything links.  A cov mismatch does not fail at link time -- it fails
   later, at HIP module load, with an error that points nowhere near the
   cause.  RCCL emits cov=6 (``amdhsa_code_object_version 600``) and FlyDSL
   lowers with ``abi=600`` (``rocdl-attach-target`` before FlyDSL 0.5.5, the
   ``#rocdl.target`` attribute from 0.5.5); this module asserts they agree and
   raises at import rather than letting a doomed kernel compile.  The same
   goes for the target chip: a gfx950 bitcode linked into a gfx942 kernel
   carries the wrong inline asm and SDMA packet formats.

3. **Slim** it.  This is not an optimization -- it is load-bearing, and
   without it nothing in this package works.  See ``slim_bitcode`` below.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Sequence

__all__ = [
    "RcclBitcodeError",
    "find_bitcode",
    "bitcode_code_object_version",
    "flydsl_code_object_version",
    "check_abi",
    "bitcode_target_chip",
    "flydsl_target_chip",
    "check_target",
    "bitcode_gin_backend_mask",
    "check_gin_backend",
    "slim_bitcode",
    "b128_store_mode",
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


def _bc_names(chip: str | None) -> list[str]:
    """File names to try in one directory, the per-arch build first."""
    return ([f"librccl_device.{chip}.bc"] if chip else []) + [_BC_NAME]


def _candidates(chip: str | None = None) -> Iterable[tuple[str, Path]]:
    explicit = os.environ.get("RCCL_DEVICE_BC")
    if explicit:
        path = Path(explicit)
        if path.is_dir():
            for name in _bc_names(chip):
                yield f"$RCCL_DEVICE_BC/{name}", path / name
        else:
            yield "$RCCL_DEVICE_BC", path
    for var in ("RCCL_HOME", "ROCM_PATH"):
        root = os.environ.get(var)
        if root:
            for name in _bc_names(chip):
                for sub in ("lib", "lib/rccl"):
                    yield f"${var}/{sub}/{name}", Path(root) / sub / name


def find_bitcode(chip: str | None = None) -> Path:
    """Locate ``librccl_device.bc``, preferring ``librccl_device.<chip>.bc``.

    ``chip`` defaults to the target FlyDSL compiles for (see
    :func:`flydsl_target_chip`); with no FlyDSL, only the plain name is tried.
    Raises with the actual build command when it cannot be found -- the
    default-OFF switch means "missing" is the expected state, not an
    exceptional one, so the error has to teach.
    """
    if chip is None:
        chip = flydsl_target_chip()
    explicit = os.environ.get("RCCL_DEVICE_BC")
    tried: list[str] = []
    for label, path in _candidates(chip):
        # An explicit $RCCL_DEVICE_BC that resolves to nothing is an error, not
        # a reason to pick up some other build from $RCCL_HOME or $ROCM_PATH.
        if explicit and not label.startswith("$RCCL_DEVICE_BC"):
            break
        tried.append(f"  {label} -> {path}")
        if path.is_file():
            return path

    searched = "\n".join(tried) if tried else "  (no relevant env vars set)"
    if explicit:
        searched += "\n  ($RCCL_DEVICE_BC is set, so $RCCL_HOME and $ROCM_PATH were not searched)"
    arch = chip or "<arch>"
    raise RcclBitcodeError(
        f"could not locate {_BC_NAME}"
        + (f" for {chip}" if chip else "") + ".\n"
        f"Searched:\n{searched}\n\n"
        "RCCL does not build this by default and no ROCm wheel ships it. "
        "Build it from source:\n\n"
        "    cmake -B build/release -DNCCL_EMIT_LLVM_IR=ON "
        f"-DBITCODE_LIB_ARCH={arch} -DGPU_TARGETS={arch} .\n"
        "    cmake --build build/release --target llvm_ir -j $(nproc)\n\n"
        "(add -DBITCODE_LIB_ARCHS=\"gfx942;gfx950;gfx1250\" for one bitcode "
        "per MI system, and -DENABLE_ROCSHMEM_GIN=ON for the SDMA GIN "
        "backend), then point RCCL_DEVICE_BC at build/release/lib.\n"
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


# ``abi=600`` in a pass-pipeline fragment (FlyDSL <= 0.5.x before 0.5.5) and
# ``abi = "600"`` inside a ``#rocdl.target<...>`` attribute (FlyDSL >= 0.5.5).
_ABI_RE = re.compile(r'\babi\s*=\s*"?(\d+)"?')
# A processor name, suffix included (gfx1250-strict, gfx9-4-generic); target-ID
# features follow a ':' and are not part of it.
_GFX = r"gfx[0-9a-z]+(?:-[0-9a-z]+)*"
# ``chip=gfx950`` in the pipeline fragment, ``chip = "gfx950"`` in the attribute.
_CHIP_RE = re.compile(r'\bchip\s*=\s*"?(' + _GFX + ")")


def _abi_from_backend(backend) -> tuple[int | None, list[str]]:
    """Find the cov FlyDSL's ROCm backend lowers to, wherever it states it.

    Returns ``(cov or None, places_searched)``.
    """
    value, searched = _target_attr(backend, _ABI_RE)
    return (int(value) if value is not None else None), searched


def _chip_from_backend(backend) -> tuple[str | None, list[str]]:
    """Find the target chip FlyDSL's ROCm backend compiles for."""
    return _target_attr(backend, _CHIP_RE)


def _target_attr(backend, pattern: re.Pattern) -> tuple[str | None, list[str]]:
    """Read one setting of FlyDSL's ROCm target, wherever it states it.

    Returns ``(value or None, places_searched)``.  Two layouts exist:

    * FlyDSL before 0.5.5 attaches the target in the pass pipeline:
      ``rocdl-attach-target{... abi=600 ...}`` in ``pipeline_fragments()``.
    * FlyDSL 0.5.5 moved every compile option into the one
      ``#rocdl.target<O = 2, ..., abi = "600">`` attribute returned by
      ``gpu_module_targets()``; the pipeline no longer names ``abi``.

    Both are tried, newest first.  ``gpu_module_targets`` changed signature
    between versions (no arguments in 0.5.0, keyword ``compile_hints`` in
    0.5.5) and returns an empty list where the pipeline carries the target,
    so each call is guarded.
    """
    searched: list[str] = []

    targets_fn = getattr(backend, "gpu_module_targets", None)
    if targets_fn is not None:
        searched.append("gpu_module_targets()")
        for call in (lambda: targets_fn(compile_hints={}), lambda: targets_fn()):
            try:
                targets = list(call() or ())
            except TypeError:
                continue
            for t in targets:
                if "rocdl.target" in t:
                    m = pattern.search(t)
                    if m:
                        return m.group(1), searched
            break

    frags_fn = getattr(backend, "pipeline_fragments", None)
    if frags_fn is not None:
        searched.append("pipeline_fragments() rocdl-attach-target")
        for frag in frags_fn(compile_hints={}):
            if "rocdl-attach-target" in frag:
                m = pattern.search(frag)
                if m:
                    return m.group(1), searched

    return None, searched


def flydsl_code_object_version() -> int:
    """Read the cov FlyDSL will lower to, from its own backend.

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

    cov, searched = _abi_from_backend(get_backend())
    if cov is None:
        raise RcclBitcodeError(
            "could not find FlyDSL's code object version (abi=) in "
            + " or ".join(searched or ["its ROCm backend"])
            + "; cannot verify ABI compatibility with the RCCL bitcode."
        )
    return cov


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


_TARGET_CPU_RE = re.compile(r'"target-cpu"="(' + _GFX + ')"')


def _disassemble(bc: Path | str) -> str:
    out = subprocess.run(
        [_llvm_tool("llvm-dis"), str(bc), "-o", "-"],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        raise RcclBitcodeError(f"llvm-dis failed on {bc}:\n{out.stderr.strip()}")
    return out.stdout


def bitcode_target_chip(bc: Path | str) -> str | None:
    """The ``target-cpu`` the bitcode was compiled for (None if it names none)."""
    m = _TARGET_CPU_RE.search(_disassemble(bc))
    return m.group(1) if m else None


def flydsl_target_chip() -> str | None:
    """The chip FlyDSL compiles for, or None when FlyDSL cannot say.

    Best effort, unlike :func:`flydsl_code_object_version`: it only picks
    which bitcode to load, and :func:`check_target` re-checks the choice.
    The same caveat applies: FlyDSL auto-detects the chip from the node it
    runs on.
    """
    try:
        from flydsl.compiler.backends import get_backend
        chip, _ = _chip_from_backend(get_backend())
    except Exception:  # noqa: BLE001 - no FlyDSL, or no GPU to detect
        return None
    return chip


def check_target(
    bc: Path | str, chip: str | None = None, *, strict: bool = True
) -> tuple[str | None, str | None]:
    """Assert the bitcode was built for the chip FlyDSL compiles for.

    Returns ``(bitcode_chip, flydsl_chip)``; either is None when unknown, and
    an unknown side is not a mismatch.  ``chip`` overrides FlyDSL's.
    """
    bc_chip = bitcode_target_chip(bc)
    fly_chip = chip if chip is not None else flydsl_target_chip()
    if strict and bc_chip and fly_chip and bc_chip != fly_chip:
        raise RcclBitcodeError(
            f"target mismatch: {bc} is built for {bc_chip}, FlyDSL compiles "
            f"for {fly_chip}.\n"
            "The device code differs per architecture (inline asm; SDMA "
            "packet formats on gfx1250), so the link would produce a wrong "
            f"kernel. Build librccl_device.{fly_chip}.bc "
            f"(-DBITCODE_LIB_ARCHS={fly_chip}) and point RCCL_DEVICE_BC at "
            "its directory."
        )
    return bc_chip, fly_chip


# --------------------------------------------------------------------------
# GIN backends compiled into the bitcode
# --------------------------------------------------------------------------

#: ncclGinType_t / NCCL_NET_DEVICE_GIN_* values; bit N of the backend mask is
#: backend N (NCCL_GIN_BACKEND_MASK_ALL in gin_device_common.h).
GIN_BACKEND_NAMES = {
    2: "PROXY",
    3: "GDAKI",
    4: "GPI",
    5: "EFA_GDA",
    6: "ROCSHMEM_GDA",
    7: "ANVIL_SDMA",
}

_MASK_FN = "ncclGin_BackendMaskAll"


def _gin_mask_from_ir(ir: str) -> int | None:
    """The constant ``ncclGin_BackendMaskAll`` returns, from textual IR."""
    m = re.search(
        r"^define[^\n]*@" + _MASK_FN + r"\(\)[^\n]*\{\n(.*?)^\}",
        ir, re.MULTILINE | re.DOTALL,
    )
    if not m:
        return None
    ret = re.search(r"\bret i32 (-?\d+)\b", m.group(1))
    return (int(ret.group(1)) & 0xFFFFFFFF) if ret else None


def bitcode_gin_backend_mask(bc: Path | str | None = None) -> int:
    """GIN backends the bitcode's device code dispatches over, as a bit mask.

    ncclGinCallImpl only switches over these; a communicator whose GIN
    backend is not among them hits ``__builtin_unreachable`` on the device.
    """
    bc = Path(bc) if bc is not None else find_bitcode()
    mask = _gin_mask_from_ir(_disassemble(bc))
    if mask is None:
        raise RcclBitcodeError(
            f"{bc} has no constant {_MASK_FN}(); cannot tell which GIN "
            "backends it was compiled with. Rebuild it from this branch's "
            "bindings/ir."
        )
    return mask


def _gin_names(mask: int) -> str:
    names = [GIN_BACKEND_NAMES.get(i, str(i)) for i in range(32) if mask >> i & 1]
    return ", ".join(names) or "none"


def check_gin_backend(comm_or_type, bc: Path | str | None = None, *,
                      railed: bool = False) -> int:
    """Assert the communicator's GIN backend is compiled into the bitcode.

    ``comm_or_type`` is a :class:`nccl.core.Communicator` (its ``gin_type``,
    or ``railed_gin_type`` with ``railed=True``) or a GIN type value.  Call it
    on the host before launching a kernel that uses GIN: the device code
    gives no error for a missing backend, it is undefined behavior.  Returns
    the GIN type checked; ``NONE`` (0, no GIN) always passes.
    """
    if hasattr(comm_or_type, "gin_type"):
        gin = comm_or_type.railed_gin_type if railed else comm_or_type.gin_type
    else:
        gin = comm_or_type
    gin = int(gin)
    if gin == 0:
        return gin
    bc = Path(bc) if bc is not None else find_bitcode()
    mask = bitcode_gin_backend_mask(bc)
    if not mask >> gin & 1:
        name = GIN_BACKEND_NAMES.get(gin, str(gin))
        hint = (" Rebuild RCCL with -DENABLE_ROCSHMEM_GIN=ON so the bitcode "
                "carries the SDMA backend." if gin == 7 else
                " Select a compiled backend with NCCL_GIN_TYPE.")
        raise RcclBitcodeError(
            f"the communicator's GIN backend {name} ({gin}) is not compiled "
            f"into {bc} (compiled: {_gin_names(mask)}).{hint}"
        )
    return gin


# --------------------------------------------------------------------------
# 3. Slimming -- required, not optional
# --------------------------------------------------------------------------

_SLIM_CACHE: dict[tuple[str, tuple[str, ...], str], Path] = {}
_slim_dir: Path | None = None


def _private_slim_dir() -> Path:
    """This process's directory for slimmed bitcode (mode 0700), removed at exit."""
    global _slim_dir
    if _slim_dir is None:
        _slim_dir = Path(tempfile.mkdtemp(prefix="rccl_device_slim_"))
        atexit.register(shutil.rmtree, _slim_dir, True)
    return _slim_dir


def slim_bitcode(
    bc: Path | str,
    symbols: Sequence[str],
    *,
    out: Path | str | None = None,
    cache: bool = True,
    store_mode: str | None = None,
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
    and reaches ``postGfd`` -> ``storeGfdChunk`` (``gin_proxy.h``), which
    emits ``llvm.amdgcn.global.store.b128(..., metadata !{!""})`` -- the
    empty (system) syncscope.  FlyDSL's LLVM has no EVT for that metadata
    operand and aborts with the same ``Unknown type!`` (D8).  ``_lower_b128``
    rewrites those calls before codegen; see its docstring for which lowering
    is used and why the default is atomic, not nontemporal.

    ``store_mode`` selects that lowering (default: ``$NCCL4PY_FLYDSL_B128_STORE``,
    else ``"atomic"``).  It is part of the cache key and the output file name,
    so slims built with different lowerings never alias each other.
    """
    bc = Path(bc)
    syms = tuple(sorted(set(symbols)))
    if not syms:
        raise RcclBitcodeError("slim_bitcode requires at least one symbol")

    mode = b128_store_mode(store_mode)
    key = (str(bc.resolve()), syms, mode)
    if cache and key in _SLIM_CACHE:
        cached = _SLIM_CACHE[key]
        if cached.is_file():
            return cached

    if out is None:
        fd, name = tempfile.mkstemp(prefix="slim_", suffix=f"_{mode}.bc", dir=_private_slim_dir())
        os.close(fd)
        out = name
    out = Path(out)

    llvm_dis = _llvm_tool("llvm-dis")
    llvm_as = _llvm_tool("llvm-as")
    opt = _llvm_tool("opt")

    # Written beside `out` and renamed into place, so a reader never sees a partial file.
    partial = out.with_name(f".{out.name}.{os.getpid()}.partial")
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
        text = _lower_b128(text, mode)
        full_ll.write_text(text)

        _run([llvm_as, str(full_ll), "-o", str(noused_bc)], "llvm-as")
        _run(
            [
                opt,
                "-passes=internalize,globaldce",
                f"-internalize-public-api-list={','.join(syms)}",
                str(noused_bc),
                "-o",
                str(partial),
            ],
            "opt",
        )

    try:
        _verify_slim(partial, syms)
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)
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


#: Environment override for the b128 store lowering; see ``_lower_b128``.
B128_STORE_ENV = "NCCL4PY_FLYDSL_B128_STORE"

#: Accepted lowerings for the syncscope-carrying b128 stores.
B128_STORE_MODES = ("atomic", "nontemporal")


def b128_store_mode(mode: str | None = None) -> str:
    """Resolve the b128 store lowering: explicit arg, then env, then atomic."""
    if mode is None:
        mode = os.environ.get(B128_STORE_ENV) or "atomic"
    mode = mode.strip().lower()
    if mode == "nt":
        mode = "nontemporal"
    if mode not in B128_STORE_MODES:
        raise RcclBitcodeError(
            f"unknown b128 store lowering {mode!r} (from ${B128_STORE_ENV} or "
            f"store_mode=); expected one of {', '.join(B128_STORE_MODES)}."
        )
    return mode


def _atomic_store_repl() -> Callable[["re.Match[str]"], str]:
    n = [0]

    def repl(m: "re.Match[str]") -> str:
        ptr, val = m.group(1), m.group(2)
        t = f"%__rccl_b128_{n[0]}"
        n[0] += 1
        return (
            f"{t}_v = bitcast <4 x i32> {val} to <2 x i64>\n"
            f"  {t}_lo = extractelement <2 x i64> {t}_v, i64 0\n"
            f"  {t}_hi = extractelement <2 x i64> {t}_v, i64 1\n"
            f"  {t}_p = getelementptr inbounds i8, ptr addrspace(1) {ptr}, i64 8\n"
            f"  store atomic i64 {t}_lo, ptr addrspace(1) {ptr} monotonic, align 8\n"
            f"  store atomic i64 {t}_hi, ptr addrspace(1) {t}_p monotonic, align 8"
        )
    return repl


def _lower_b128(text: str, mode: str | None = None) -> str:
    """Rewrite syncscope-carrying b128 intrinsics into ops FlyDSL can lower.

    Their ``metadata`` operand (an empty, i.e. system, syncscope string) has
    no EVT in the LLVM FlyDSL lowers with, so any reachable call aborts
    codegen with ``Unknown type!`` (D8).

    **Stores** -- every one in the bitcode is ``storeGfdChunk`` in
    ``gin_proxy.h``: one 16-byte chunk of a GIN request descriptor (GFD)
    written into the host-mapped proxy queue.  The CPU proxy thread polls
    that queue, so the store must become visible *system-wide while the
    kernel is still running*.

    * ``"atomic"`` (default): two ``store atomic i64 ... monotonic`` (no
      syncscope = system).  This is exactly RCCL's own non-dwordx4 fallback
      in ``storeGfdChunk`` (two ``__scoped_atomic_store_n(...,
      __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)``).  Each qword carries its
      own flag bit and ``proxyGinPollGfd`` validates them individually, so
      the two halves need visibility, not ordering.  On gfx942/gfx950 this
      is ``global_store_dwordx2 ... sc0 sc1``.
    * ``"nontemporal"``: one ``store <4 x i32> ... !nontemporal``
      (``global_store_dwordx4 ... nt``).  This was the original lowering and
      is **unsafe for GIN**: upstream's comment on that fallback says
      ``__builtin_nontemporal_store`` "is only a cache hint: the line can
      stay in L2 until kernel exit, so a same-kernel flush() (or put +
      wait-for-reply) hangs".  Measured: GIN world/rail/hybrid barriers and
      same-kernel put + wait-for-signal hang 6/6 with it and pass with
      ``atomic`` (D10).  Kernels that only post requests and exit pass with
      either, which is why the hang went unnoticed.  Kept only as an opt-in
      (``$NCCL4PY_FLYDSL_B128_STORE=nontemporal``) for A/B measurement;
      there is no call site in the current bitcode where it is required.

    **Loads** (none are reachable in the 2.32.7 bitcode today) are lowered
    to a nontemporal 16-byte load in both modes, matching the device
    library's own non-dwordx4 fallback for LL lines.

    Leftover call forms the patterns do not recognise (e.g. a constant
    vector operand) are caught by ``_verify_slim`` rather than reaching the
    backend.
    """
    mode = b128_store_mode(mode)
    if "@llvm.amdgcn.global." not in text or ".b128(" not in text:
        return text
    ids = [int(m) for m in re.findall(r"^!(\d+) = ", text, re.MULTILINE)]
    nt = f"!{max(ids, default=0) + 1}"
    if mode == "atomic":
        text, n_st = _B128_STORE_RE.subn(_atomic_store_repl(), text)
    else:
        text, n_st = _B128_STORE_RE.subn(
            rf"store <4 x i32> \2, ptr addrspace(1) \1, align 16, !nontemporal {nt}",
            text,
        )
    text, n_ld = _B128_LOAD_RE.subn(
        rf"\1 = load <4 x i32>, ptr addrspace(1) \2, align 16, !nontemporal {nt}",
        text,
    )
    if (n_st and mode == "nontemporal") or n_ld:
        text = text.rstrip("\n") + f"\n{nt} = !{{i32 1}}\n"
    if n_st or n_ld:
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

def resolve(
    symbols: Sequence[str], *, check: bool = True, store_mode: str | None = None,
    chip: str | None = None,
) -> Path:
    """Find, validate and slim in one call. The normal entry point.

    ``chip`` defaults to FlyDSL's target (:func:`flydsl_target_chip`).
    """
    if chip is None:
        chip = flydsl_target_chip()
    bc = find_bitcode(chip)
    if check:
        check_abi(bc)
        check_target(bc, chip)
    return slim_bitcode(bc, symbols, store_mode=store_mode)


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
