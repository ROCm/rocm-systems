# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Callable RCCL device-API wrappers for use inside a ``@flyc.kernel``.

Every wrapper is generated from :data:`_ops.RCCL_DEVICE_FUNCTIONS`; there
are no hand-written bindings.  Import and call them from kernel code::

    from nccl.core.device.flydsl import ops

    @flyc.kernel
    def k(out: fx.Int32, coop: fx.Int32):
        ops.coop_init_warp(coop)
        r = ops.coop_thread_rank(coop)

Pointers cross the FFI as ``uint64``.  FlyDSL's kernel arguments cannot
carry a 64-bit integer directly, so callers split addresses into two
``Int32`` halves host-side and reassemble with :func:`recombine`.

Binding is lazy: the bitcode is resolved, ABI-checked and slimmed on first
attribute access, not at import.  Importing this module on a login node
with no ROCm therefore works; calling into it does not.
"""

from __future__ import annotations

from typing import Any, Callable

from . import _bitcode
from ._ops import COOP_ANY_BYTES, RCCL_DEVICE_FUNCTIONS, SYMBOLS

__all__ = [
    "COOP_ANY_BYTES",
    "recombine",
    "bitcode_path",
    *RCCL_DEVICE_FUNCTIONS.keys(),
]

_bound: dict[str, Callable[..., Any]] = {}
_slim_bc: str | None = None


def bitcode_path() -> str:
    """Path to the slimmed bitcode, building it on first call.

    Slims to whichever of the table's symbols the bitcode actually has.
    Fix-dependent symbols (the ncclDevComm_* accessors, the [D] ``_P``
    shims) are absent from a stock RCCL build, and asking ``internalize``
    to keep a symbol that does not exist is an error -- so the set is
    narrowed to what is present rather than assumed.
    """
    global _slim_bc
    if _slim_bc is None:
        # SYMBOLS already holds C symbol names. has_symbols() returns False
        # for EVERY symbol when llvm-dis is missing (it swallows the
        # RcclBitcodeError), which looks identical to a bad bitcode -- so
        # compare against exported_symbols() and let a missing tool raise.
        _have = set(_bitcode.exported_symbols())
        wanted = [s for s in SYMBOLS if s in _have]
        if not wanted:
            raise _bitcode.RcclBitcodeError(
                "none of this package's symbols are present in the bitcode"
            )
        _slim_bc = str(_bitcode.resolve(wanted))
    return _slim_bc


def _bind(name: str) -> Callable[..., Any]:
    """Build one wrapper from its metadata row."""
    from flydsl.compiler.extern_link import link_extern
    from flydsl.expr.extern import ffi

    spec = RCCL_DEVICE_FUNCTIONS[name]
    return link_extern(
        ffi(spec["symbol"], list(spec["args"]), spec["ret"]),
        bitcode_path=bitcode_path(),
    )


def __getattr__(name: str) -> Any:
    """Lazily bind on first use (PEP 562)."""
    if name not in RCCL_DEVICE_FUNCTIONS:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}. "
            f"Available: {', '.join(sorted(RCCL_DEVICE_FUNCTIONS))}"
        )
    if name not in _bound:
        _bound[name] = _bind(name)
    return _bound[name]


def __dir__() -> list[str]:
    return sorted(__all__)


# ---------------------------------------------------------------------------
# Device-side helpers
# ---------------------------------------------------------------------------

def recombine(lo, hi):
    """Rebuild a 64-bit address from two ``Int32`` kernel arguments.

    FlyDSL kernel parameters cannot carry a 64-bit integer, so the host
    splits a device pointer with :func:`split_pointer` and the kernel puts
    it back together here.  The result stays an integer -- use
    :func:`as_global_ptr` at the point of dereference, which is what makes
    the round-trip safe: the address space is restored explicitly at the
    use site rather than being carried through the FFI.
    """
    import flydsl.expr as fx

    return ((fx.Uint64(fx.Uint32(hi)) << 32) | fx.Uint64(fx.Uint32(lo))).ir_value()


def split_pointer(ptr: int) -> tuple[int, int]:
    """Host-side counterpart of :func:`recombine`."""
    return ptr & 0xFFFFFFFF, (ptr >> 32) & 0xFFFFFFFF


def as_global_ptr(addr, elem_type=None):
    """Turn an integer address into a global-address-space pointer."""
    import flydsl.expr as fx

    if elem_type is None:
        elem_type = fx.Int32.ir_type
    return fx.inttoptr(
        fx.PointerType.get(elem_type, fx.AddressSpace.Global, 4),
        fx.Uint64(addr),
    )
