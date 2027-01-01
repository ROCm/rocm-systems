# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Resolution, ABI validation and slimming of ``librccl_device.bc``.

Three jobs, in order:

1. **Find** the bitcode. ``$RCCL_DEVICE_BC`` wins (file or directory);
   otherwise ``lib/rccl`` (where RCCL installs it), then ``lib`` (a build
   tree), under ``$RCCL_HOME`` and then ``$ROCM_PATH``. The device code is
   per architecture, so under each directory ``librccl_device.<chip>.bc``
   for the kernel's target chip is preferred over plain ``librccl_device.bc``.
   There is no wheel fallback -- unlike NVIDIA's ``nvidia-nccl-cu12``, no
   ROCm wheel ships ``librccl_device.bc``, because ``EMIT_LLVM_IR`` is OFF
   by default and the artifact must be built from source.

2. **Check the code object version and target** of both sides before
   anything links.  A cov mismatch does not fail at link time -- it fails
   later, at HIP module load, with an error that points nowhere near the
   cause.  RCCL emits cov=6 (``amdhsa_code_object_version 600``) and FlyDSL
   lowers with ``abi=600`` (``rocdl-attach-target`` before FlyDSL 0.5.5, the
   ``#rocdl.target`` attribute from 0.5.5); ``check_abi`` and ``check_target``,
   called from ``resolve``, assert they agree and raise rather than letting a
   doomed kernel compile.  The same goes for the target chip: a gfx950
   bitcode linked into a gfx942 kernel carries the wrong inline asm and SDMA
   packet formats.

3. **Slim** it.  This is not an optimization -- it is load-bearing, and
   without it nothing in this package works.  See ``slim_bitcode`` below.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Sequence

try:
    import grp
    import pwd
except ImportError:  # not POSIX
    grp = pwd = None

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
    "exported_symbols",
    "has_symbols",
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
    # `make install` puts the bitcode in lib/rccl/ (CMakeLists.txt); a build
    # tree has it in lib/.
    for var in ("RCCL_HOME", "ROCM_PATH"):
        root = os.environ.get(var)
        if root:
            for name in _bc_names(chip):
                for sub in ("lib/rccl", "lib"):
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


def _disassemble(bc: Path | str) -> str:
    """Textual IR of ``bc``."""
    res = subprocess.run(
        [_llvm_tool("llvm-dis"), str(bc), "-o", "-"],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RcclBitcodeError(f"llvm-dis failed on {bc}:\n{res.stderr.strip()}")
    return res.stdout


_COV_RE = re.compile(r'"amdhsa_code_object_version",\s*i32\s*(\d+)')


def bitcode_code_object_version(bc: Path | str) -> int:
    """Read the cov the bitcode was built with, from its module flags."""
    return _cov_in_ir(_disassemble(bc), bc)


def _cov_in_ir(ir: str, bc: Path | str) -> int:
    m = _COV_RE.search(ir)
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


def check_abi(bc: Path | str, *, strict: bool = True, ir: str | None = None) -> tuple[int, int]:
    """Assert RCCL's and FlyDSL's code object versions agree.

    Returns ``(bitcode_cov, flydsl_cov)``.  With ``strict=False`` a mismatch
    is returned rather than raised, for diagnostics.  ``ir`` is the
    bitcode's textual IR, when the caller has already disassembled it.
    """
    bc_cov = bitcode_code_object_version(bc) if ir is None else _cov_in_ir(ir, bc)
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


def bitcode_target_chip(bc: Path | str) -> str | None:
    """The ``target-cpu`` the bitcode was compiled for (None if it names none)."""
    return _chip_in_ir(_disassemble(bc))


def _chip_in_ir(ir: str) -> str | None:
    m = _TARGET_CPU_RE.search(ir)
    return m.group(1) if m else None


def flydsl_target_chip() -> str | None:
    """The chip FlyDSL compiles for (auto-detected on this node), or None if it cannot say.

    Best effort, unlike :func:`flydsl_code_object_version`: it picks which
    bitcode to load, and :func:`check_target` re-checks the choice; when it
    cannot say, :func:`resolve` needs ``chip=``.  The same caveat applies:
    FlyDSL auto-detects the chip from the node it runs on.
    """
    try:
        from flydsl.compiler.backends import get_backend
        chip, _ = _chip_from_backend(get_backend())
    except Exception:  # noqa: BLE001 - no FlyDSL, or no GPU to detect
        return None
    return chip


def check_target(
    bc: Path | str, chip: str | None = None, *, strict: bool = True, ir: str | None = None
) -> tuple[str | None, str | None]:
    """Assert the bitcode was built for the chip FlyDSL compiles for.

    ``chip`` names the target when FlyDSL cannot report one.  When FlyDSL
    does, ``chip`` must agree with it: FlyDSL compiles the kernel for its own
    chip whatever ``chip`` says.  Returns ``(bitcode_chip, target_chip)``,
    where ``target_chip`` is FlyDSL's chip when it reports one (with
    ``strict=False`` too), else ``chip``; either is None when unknown, and an
    unknown side is not a mismatch.
    ``ir`` is the bitcode's textual IR, when the caller has already
    disassembled it.

    Chips are compared as names, suffix included: a generic bitcode
    (``gfx9-4-generic``) is refused for gfx942, and a gfx1250 one for
    gfx1250-strict.

    Either side can be the wrong one.  A pip ROCm toolchain makes FlyDSL
    detect plain gfx1250 on gfx1250-strict hardware, and a gfx1250 kernel
    there is invalid, so both errors also name ``FLYDSL_GPU_ARCH``, which
    sets FlyDSL's chip.
    """
    bc_chip = bitcode_target_chip(bc) if ir is None else _chip_in_ir(ir)
    fly_chip = flydsl_target_chip()
    if strict and chip and fly_chip and chip != fly_chip:
        raise RcclBitcodeError(
            f"chip={chip} disagrees with the chip FlyDSL compiles for on this "
            f"node, {fly_chip}, so the kernel would be built for {fly_chip}. "
            f"Drop chip=, or, if {chip} is this GPU's chip and FlyDSL "
            f"detected the wrong one, set FLYDSL_GPU_ARCH={chip}."
        )
    target = fly_chip or chip
    if strict and bc_chip and target and bc_chip != target:
        fix = (f"Build librccl_device.{target}.bc "
               f"(-DBITCODE_LIB_ARCHS={target}) and point RCCL_DEVICE_BC at "
               "its directory")
        if fly_chip:
            fix += (f", or, if {bc_chip} is this GPU's chip and FlyDSL "
                    f"detected the wrong one, set FLYDSL_GPU_ARCH={bc_chip}")
        raise RcclBitcodeError(
            f"target mismatch: {bc} is built for {bc_chip}, FlyDSL compiles "
            f"for {target}.\n"
            "The device code differs per architecture (inline asm; SDMA "
            "packet formats on gfx1250), so the link would produce a wrong "
            f"kernel. {fix}."
        )
    return bc_chip, target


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
                      requirements=None) -> int:
    """Assert the device communicator's GIN backend is compiled into the bitcode.

    The kernel dispatches on the backend of the device communicator, which
    ``create_dev_comm`` picks as RCCL's ``ncclGinDevCommSetup`` does:
    ``requirements.gin_type`` (the :class:`nccl.core.NCCLDevCommRequirements`
    passed to ``create_dev_comm``) when it names one, else the communicator's
    default backend.  ``comm_or_type`` is a :class:`nccl.core.Communicator`,
    whose default is its ``railed_gin_type`` (``gin_type`` reads ``NONE``
    unless GIN reaches every rank), or a GIN type value taken as the default.

    A request for ``NONE`` falls through to another active backend only when
    the default cannot serve it; set ``requirements.gin_type`` to pin it.
    Call this on the host before launching a kernel that uses GIN: the device
    code gives no error for a missing backend, it is undefined behavior.
    Returns the GIN type checked; ``NONE`` (0, no GIN) always passes.
    """
    gin = int(getattr(requirements, "gin_type", None) or 0)
    if gin == 0:
        if hasattr(comm_or_type, "railed_gin_type"):
            gin = int(comm_or_type.railed_gin_type)
        else:
            gin = int(comm_or_type)
    if gin == 0:
        return gin
    bc = Path(bc) if bc is not None else find_bitcode()
    mask = bitcode_gin_backend_mask(bc)
    if not mask >> gin & 1:
        name = GIN_BACKEND_NAMES.get(gin, str(gin))
        hint = (" Rebuild RCCL with -DENABLE_ROCSHMEM_GIN=ON so the bitcode "
                "carries the SDMA backend." if gin == 7 else
                " Request a compiled backend with NCCLDevCommRequirements.gin_type "
                "or NCCL_GIN_TYPE.")
        raise RcclBitcodeError(
            f"the device communicator's GIN backend {name} ({gin}) is not compiled "
            f"into {bc} (compiled: {_gin_names(mask)}).{hint}"
        )
    return gin


# --------------------------------------------------------------------------
# 3. Slimming -- required, not optional
# --------------------------------------------------------------------------

_SLIM_CACHE: dict[tuple[str, tuple[str, ...], str], Path] = {}

#: Environment override for the directory that holds slimmed bitcode.
SLIM_CACHE_ENV = "NCCL4PY_FLYDSL_CACHE_DIR"

_SLIM_TOOLS = ("llvm-dis", "llvm-as", "opt")


def _private_group(gid: int) -> bool:
    """True for this user's own group: named after the user, with no other members.

    With user-private groups, umask 002 is the usual default and leaves
    directories group-writable, but the group is only this user.
    """
    if grp is None or pwd is None or gid != os.getgid():
        return False
    try:
        user = pwd.getpwuid(os.getuid()).pw_name
        group = grp.getgrgid(gid)
    except KeyError:
        return False
    return group.gr_name == user and set(group.gr_mem) <= {user}


def _open_to_others(st: os.stat_result, owners: Sequence[int], sticky_ok: bool) -> str | None:
    """Why a user outside ``owners`` could change entries in a directory, or None.

    The sticky bit stops others renaming entries they do not own, but not the
    directory's owner, so ``owners`` applies either way.
    """
    if st.st_uid not in owners:
        return f"owned by uid {st.st_uid}"
    if sticky_ok and st.st_mode & stat.S_ISVTX:
        return None
    if st.st_mode & 0o002:
        return f"writable by others (mode {st.st_mode & 0o7777:o})"
    if st.st_mode & 0o020 and not _private_group(st.st_gid):
        return f"writable by group {st.st_gid} (mode {st.st_mode & 0o7777:o})"
    return None


def _mkdir_private(d: Path) -> None:
    """Create ``d`` and each missing directory above it with mode 0700.

    ``Path.mkdir(parents=True)`` gives the missing parents the umask's mode,
    which ``_slim_cache_dir`` would then reject under umask 002.
    """
    missing = []
    while not d.is_dir():
        missing.append(d)
        if d.parent == d:
            break
        d = d.parent
    for p in reversed(missing):
        p.mkdir(mode=0o700, exist_ok=True)


def _slim_cache_dir() -> Path:
    """The per-user directory for slimmed bitcode, created with mode 0700.

    ``$NCCL4PY_FLYDSL_CACHE_DIR``, else ``$XDG_CACHE_HOME/nccl4py/flydsl``,
    else ``~/.cache/nccl4py/flydsl``.  File names in it are predictable, so it
    must belong to this user and be closed to everyone else, and no one else
    may be able to swap it: the path is resolved, and every directory above it
    must belong to root or this user and be closed to others, unless it has
    the sticky bit.  Group write is allowed only for this user's private group.
    """
    root = os.environ.get(SLIM_CACHE_ENV)
    if root:
        d = Path(root)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        d = (Path(xdg) if xdg else Path.home() / ".cache") / "nccl4py" / "flydsl"
    try:
        _mkdir_private(d)
        d = d.resolve(strict=True)
    except OSError as e:
        raise RcclBitcodeError(
            f"cannot create {d} for slimmed bitcode: {e}. Set ${SLIM_CACHE_ENV} "
            "to a writable directory."
        ) from e
    if hasattr(os, "getuid"):
        uid = os.getuid()
        why = _open_to_others(d.stat(), (uid,), sticky_ok=False)
        if why:
            raise RcclBitcodeError(
                f"{d} must be owned by this user and not writable by group or "
                f"others ({why}); fix it or set ${SLIM_CACHE_ENV} to a private "
                "directory."
            )
        for parent in d.parents:
            why = _open_to_others(parent.stat(), (0, uid), sticky_ok=True)
            if why:
                raise RcclBitcodeError(
                    f"{parent} is {why}, so another user could replace {d}; set "
                    f"${SLIM_CACHE_ENV} to a directory whose parents belong to "
                    "root or this user and are closed to others."
                )
    return d


def _slim_cache_path(bc: Path, syms: Sequence[str], mode: str, tools: dict[str, str]) -> Path:
    """Where the slim of ``bc`` for ``syms`` and ``mode`` is kept.

    FlyDSL writes the link path into the ``#rocdl.target`` attribute, and its
    JIT cache key hashes that text, so the path must be the same in every
    process: a per-process name would recompile every kernel that links RCCL
    in every new process.  The name hashes everything that determines the
    file's contents -- the bitcode, the symbols, the store lowering, this
    module (which does the rewriting) and the LLVM tools -- so a slim is
    reused only when it would come out the same.
    """
    h = hashlib.sha256()

    def part(data: bytes) -> None:
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)

    part(Path(__file__).read_bytes())
    part(bc.read_bytes())
    part("\0".join(syms).encode())
    part(mode.encode())
    for name in _SLIM_TOOLS:
        st = os.stat(tools[name])
        part(f"{name}={tools[name]}:{st.st_size}:{st.st_mtime_ns}".encode())
    return _slim_cache_dir() / f"slim_{mode}_{h.hexdigest()[:32]}.bc"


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
    emits a 128-bit system-scope store intrinsic with a syncscope ``metadata``
    operand.  ``_lower_b128`` rewrites those calls before codegen; see its
    docstring for which lowering is used and why the default is atomic.

    ``store_mode`` selects that lowering (default: ``$NCCL4PY_FLYDSL_B128_STORE``,
    else ``"atomic"``).  It is part of the cache key, so slims built with
    different lowerings never alias.

    Without ``out``, the slim goes to a stable path in the per-user cache
    directory (see ``_slim_cache_path``), and a later process reuses it.
    ``cache=False`` rebuilds it.  A call with ``out`` always builds that file:
    calls naming the same ``out`` overwrite one another, so none is cached.
    """
    bc = Path(bc)
    syms = tuple(sorted(set(symbols)))
    if not syms:
        raise RcclBitcodeError("slim_bitcode requires at least one symbol")

    mode = b128_store_mode(store_mode)
    memo = cache and out is None
    key = (str(bc.resolve()), syms, mode)
    if memo and key in _SLIM_CACHE:
        cached = _SLIM_CACHE[key]
        if cached.is_file():
            return cached

    tools = {name: _llvm_tool(name) for name in _SLIM_TOOLS}
    if out is None:
        out = _slim_cache_path(bc, syms, mode, tools)
        # Published whole by os.replace below, so an existing file is complete.
        if cache and out.is_file():
            _SLIM_CACHE[key] = out
            return out
    out = Path(out)

    llvm_dis, llvm_as, opt = (tools[name] for name in _SLIM_TOOLS)

    # Written beside `out` and renamed into place, so a reader never sees a partial file.
    # mkstemp, not a predictable name: `out` may be in a shared directory.
    fd, partial_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".partial", dir=out.parent)
    os.close(fd)
    partial = Path(partial_name)
    try:
        with tempfile.TemporaryDirectory() as td:
            full_ll = Path(td) / "full.ll"
            noused_bc = Path(td) / "noused.bc"

            _run([llvm_dis, str(bc), "-o", str(full_ll)], "llvm-dis")
            text = _lower_b128(_strip_retain_pins(full_ll.read_text()), mode)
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

        _verify_slim(partial, syms)
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)
    if memo:
        _SLIM_CACHE[key] = out
    return out


def _strip_retain_pins(text: str) -> str:
    """Drop ``@llvm.used`` / ``@llvm.compiler.used`` and ``"retain"``.

    Without this, ``internalize`` is a no-op; see ``slim_bitcode``.
    """
    text = "\n".join(
        line for line in text.splitlines()
        if not line.startswith(("@llvm.used = ", "@llvm.compiler.used = "))
    )
    return text.replace(' "retain"', "")


# The AMD-only llvm.amdgcn.global.{load,store}.b128 and the upstream
# llvm.amdgcn.av.{load,store}.b128.p1 (rccl_ptr.h prefers it when the compiler
# has it) take the same operands, ending in a syncscope metadata string.
_B128_FN = r"@llvm\.amdgcn\.(?:global|av)\.{op}\.b128(?:\.p1)?\("
_B128_CALL_RE = re.compile(r"call [^\n]*" + _B128_FN.format(op="(?:load|store)"))
# The stored value is an SSA value or, once the library's loops unroll and fold
# a request descriptor, a constant vector in any of llvm-dis's three spellings.
_B128_CONST_VEC = r"<i32 -?\d+(?:, i32 -?\d+){3}>|splat \(i32 -?\d+\)|zeroinitializer"
_B128_STORE_RE = re.compile(
    r"(?:tail |musttail |notail )?call void " + _B128_FN.format(op="store")
    + r"ptr addrspace\(1\) (?:noundef )?(%[\w.]+), <4 x i32> (?:noundef )?(%[\w.]+|"
    + _B128_CONST_VEC + r"), metadata ![\w.]+\)(?: #\d+)?"
)
_B128_LOAD_RE = re.compile(
    r"(%[\w.]+) = (?:tail |musttail |notail )?call <4 x i32> " + _B128_FN.format(op="load")
    + r"ptr addrspace\(1\) (?:noundef )?(%[\w.]+), metadata ![\w.]+\)(?: #\d+)?"
)
_B128_DECL_RE = re.compile(
    r"^declare [^\n]*" + _B128_FN.format(op="(?:load|store)") + r"[^\n]*\n?",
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


def _b128_const_lanes(val: str) -> list[int] | None:
    """The four i32 lanes of a constant ``<4 x i32>`` operand, or None for an SSA value."""
    if val == "zeroinitializer":
        return [0] * 4
    if m := re.fullmatch(r"splat \(i32 (-?\d+)\)", val):
        return [int(m.group(1))] * 4
    if val.startswith("<"):
        return [int(x) for x in re.findall(r"i32 (-?\d+)", val)]
    return None


def _b128_const_qwords(lanes: list[int]) -> tuple[int, int]:
    """The two i64 halves of ``bitcast <4 x i32> to <2 x i64>`` (little endian), as signed literals."""
    def qword(lo: int, hi: int) -> int:
        v = (lo & 0xFFFFFFFF) | ((hi & 0xFFFFFFFF) << 32)
        return v - (1 << 64) if v >= 1 << 63 else v
    return qword(lanes[0], lanes[1]), qword(lanes[2], lanes[3])


def _atomic_repls() -> tuple[Callable[["re.Match[str]"], str], Callable[["re.Match[str]"], str]]:
    """Replacements for ``_B128_STORE_RE`` / ``_B128_LOAD_RE`` sharing one temp counter."""
    n = [0]

    def tmp() -> str:
        n[0] += 1
        return f"%__rccl_b128_{n[0] - 1}"

    def store(m: "re.Match[str]") -> str:
        ptr, val, t = m.group(1), m.group(2), tmp()
        lanes = _b128_const_lanes(val)
        if lanes is not None:
            lo, hi = _b128_const_qwords(lanes)
            return (
                f"{t}_p = getelementptr inbounds i8, ptr addrspace(1) {ptr}, i64 8\n"
                f"  store atomic i64 {lo}, ptr addrspace(1) {ptr} monotonic, align 8\n"
                f"  store atomic i64 {hi}, ptr addrspace(1) {t}_p monotonic, align 8"
            )
        return (
            f"{t}_v = bitcast <4 x i32> {val} to <2 x i64>\n"
            f"  {t}_lo = extractelement <2 x i64> {t}_v, i64 0\n"
            f"  {t}_hi = extractelement <2 x i64> {t}_v, i64 1\n"
            f"  {t}_p = getelementptr inbounds i8, ptr addrspace(1) {ptr}, i64 8\n"
            f"  store atomic i64 {t}_lo, ptr addrspace(1) {ptr} monotonic, align 8\n"
            f"  store atomic i64 {t}_hi, ptr addrspace(1) {t}_p monotonic, align 8"
        )

    def load(m: "re.Match[str]") -> str:
        dst, ptr, t = m.group(1), m.group(2), tmp()
        return (
            f"{t}_p = getelementptr inbounds i8, ptr addrspace(1) {ptr}, i64 8\n"
            f"  {t}_lo = load atomic i64, ptr addrspace(1) {ptr} monotonic, align 8\n"
            f"  {t}_hi = load atomic i64, ptr addrspace(1) {t}_p monotonic, align 8\n"
            f"  {t}_v0 = insertelement <2 x i64> poison, i64 {t}_lo, i64 0\n"
            f"  {t}_v = insertelement <2 x i64> {t}_v0, i64 {t}_hi, i64 1\n"
            f"  {dst} = bitcast <2 x i64> {t}_v to <4 x i32>"
        )

    return store, load


def _lower_b128(text: str, mode: str | None = None) -> str:
    """Rewrite the 128-bit scoped intrinsics into ops FlyDSL can lower.

    Both ``llvm.amdgcn.global.{load,store}.b128`` and
    ``llvm.amdgcn.av.{load,store}.b128`` carry a syncscope ``metadata``
    operand.  FlyDSL's LLVM aborts codegen on the ``global`` form with
    ``Unknown type!``, and may predate the ``av`` form.  Both are rewritten
    the same way, at system scope whatever scope the call names, so the
    result is never weaker than the original.

    **Stores** (``storeGfdChunk`` in ``gin_proxy.h``: one 16-byte chunk of a
    GIN request descriptor written into the host-mapped proxy queue):

    * ``"atomic"`` (default): two system-scope ``store atomic i64 ...
      monotonic``, as in ``storeGfdChunk``'s own 64-bit fallback
      (``global_store_dwordx2 ... sc0 sc1`` on gfx942/gfx950).  It is the
      default because the CPU proxy polls the queue while the kernel runs,
      so the store must be visible system-wide before the kernel exits.
      Each qword carries its own flag bit, so the halves need no ordering.
    * ``"nontemporal"``: one ``store <4 x i32> ... !nontemporal``
      (``global_store_dwordx4 ... nt``).  Only a cache hint: the line can
      stay in L2 until the kernel exits, so a kernel that posts a request
      and then waits for its completion hangs.  Opt-in, for comparison.

    **Loads** become two system-scope ``load atomic i64 ... monotonic`` in
    both modes, as in ``ncclFlowLLLoad``'s 64-bit fallback: each half of an
    LL line carries its own flag, and unlike a plain or nontemporal load an
    atomic one is not hoisted out of a polling loop.

    A stored value may be an SSA value or a constant vector (an unrolled
    loop folds a descriptor chunk into ``<i32 ...>``, ``splat (i32 N)`` or
    ``zeroinitializer``); constants are stored as two i64 constants, or as
    an explicit vector in ``nontemporal`` mode.  Call forms the patterns do
    not recognise (e.g. a constant-expression pointer operand) are left for
    ``_verify_slim`` to reject.
    """
    mode = b128_store_mode(mode)
    if ".b128" not in text:
        return text
    store_repl, load_repl = _atomic_repls()
    if mode == "atomic":
        text, n_st = _B128_STORE_RE.subn(store_repl, text)
    else:
        ids = [int(m) for m in re.findall(r"^!(\d+) = ", text, re.MULTILINE)]
        nt = f"!{max(ids, default=0) + 1}"

        def nt_store(m: "re.Match[str]") -> str:
            ptr, val = m.group(1), m.group(2)
            lanes = _b128_const_lanes(val)
            if lanes is not None:
                val = "<" + ", ".join(f"i32 {x}" for x in lanes) + ">"
            return f"store <4 x i32> {val}, ptr addrspace(1) {ptr}, align 16, !nontemporal {nt}"

        text, n_st = _B128_STORE_RE.subn(nt_store, text)
        if n_st:
            text = text.rstrip("\n") + f"\n{nt} = !{{i32 1}}\n"
    text, n_ld = _B128_LOAD_RE.subn(load_repl, text)
    if (n_st or n_ld) and not _B128_CALL_RE.search(text):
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
    _check_slim_ir(_disassemble(out), wanted)


def _check_slim_ir(ir: str, wanted: Sequence[str]) -> None:
    """The textual checks behind ``_verify_slim``."""
    defines = _DEFINE_RE.findall(ir)

    missing = [s for s in wanted if f"@{s}(" not in ir]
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

    b128 = _B128_CALL_RE.findall(ir)
    if b128:
        raise RcclBitcodeError(
            f"{len(b128)} syncscope-carrying b128 intrinsic call(s) survived "
            "slimming; their metadata operand crashes codegen with "
            "'Unknown type!'. _lower_b128 did not recognise this form."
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

    ``chip`` names the target when FlyDSL cannot report one; see
    :func:`check_target`.
    """
    if chip is None:
        chip = flydsl_target_chip()
    bc = find_bitcode(chip)
    if check:
        ir = _disassemble(bc)  # one llvm-dis run serves both checks
        check_abi(bc, ir=ir)
        # check_abi has imported FlyDSL and read its target, so a missing chip
        # means FlyDSL moved it, as 0.5.5 moved abi=.  Unchecked, a bitcode for
        # any chip would pass.
        if check_target(bc, chip, ir=ir)[1] is None:
            raise RcclBitcodeError(
                "FlyDSL reports its code object version but no target chip "
                "(chip= in #rocdl.target or rocdl-attach-target), so the "
                "bitcode's target cannot be checked. Pass chip=<gfx target> "
                "to name it, or check=False to skip both checks."
            )
    return slim_bitcode(bc, symbols, store_mode=store_mode)


def exported_symbols(bc: Path | str | None = None) -> frozenset[str]:
    """Every symbol actually defined in the bitcode.

    Enumerate rather than trusting the header: symbols declared
    ``NCCL_IR_EXTERN_C`` instead of ``NCCL_IR_EXPORT`` are removed by
    ``globaldce`` at build time, so a declaration proves nothing about what
    a consumer can link.
    """
    bc = Path(bc) if bc is not None else find_bitcode()
    return frozenset(
        re.findall(r"^define[^@]*@([A-Za-z0-9_]+)\(", _disassemble(bc), re.MULTILINE)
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
