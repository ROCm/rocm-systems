# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Tests for the ``bindings/ir`` scalar-FFI fixes.

Two symbol families exist only when RCCL is built with those fixes, so
every test here skips rather than fails against a stock build:

* **ncclDevComm_\\* accessors** -- previously declared ``NCCL_IR_EXTERN_C``
  rather than ``NCCL_IR_EXPORT``, so ``globaldce`` stripped them and zero
  ``@ncclDevComm*`` defines reached the artifact.

* **The [D] ``_P`` shims** -- flat variants of entry points that take
  ``ncclCoopAny`` by value. The originals cannot be expressed by a scalar
  FFI *and* cannot be lowered by AMDGPU (``Unknown type!`` at
  ``ValueTypes.cpp:254``), so before the shims these were unreachable from
  FlyDSL by two independent mechanisms.

``ncclLocalReduceSumCopy_F32_P`` is the ReduceCopy probe because it needs
no window, team or communicator -- correctness is checkable on one GPU.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
flyc = pytest.importorskip("flydsl.compiler")
fx = pytest.importorskip("flydsl.expr")

from nccl.core.device.flydsl import _bitcode, ops  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)

DEVCOMM_SYMS = ["ncclDevComm_Rank", "ncclDevComm_NRanks",
                "ncclDevComm_LsaRank", "ncclDevComm_LsaSize"]
SHIM_SYMS = ["ncclLocalReduceSumCopy_F32_P"]
# A by-value thunk and its _P shim, both in every build with the shim layer.
BARRIER_SYMS = ["ncclLsaBarrierSessionArrive", "ncclLsaBarrierSessionArrive_P"]

_HAVE_DEVCOMM = _bitcode.has_symbols(DEVCOMM_SYMS)
_HAVE_SHIMS = _bitcode.has_symbols(SHIM_SYMS)
_HAVE_BARRIER_SHIM = _bitcode.has_symbols(BARRIER_SYMS)

needs_devcomm = pytest.mark.skipif(
    not _HAVE_DEVCOMM,
    reason="ncclDevComm_* absent: RCCL built without the NCCL_IR_EXPORT fix",
)
needs_shims = pytest.mark.skipif(
    not _HAVE_SHIMS,
    reason="ncclLocalReduceSumCopy_F32_P absent: not defined in bindings/ir",
)
needs_barrier_shim = pytest.mark.skipif(
    not _HAVE_BARRIER_SHIM,
    reason="_P shims absent: RCCL built without the [D] shim layer",
)


def _store_i32(addr, idx, val):
    ptr = ops.as_global_ptr(fx.Uint64(addr) + fx.Uint64(fx.Uint32(idx)) * 4)
    fx.generic_store(ptr, fx.Int32(val),
                     memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope="one-as")


# ---------------------------------------------------------------------------
# ncclDevComm_* accessors
# ---------------------------------------------------------------------------
#
# Field offsets are NOT 0/4/8/12. ncclDevComm leads with `magic` and
# `version` (both unsigned int), and `nRanks_rcp32` sits between nRanks and
# lsaRank. Taken from the accessors' own getelementptrs rather than from the
# struct declaration:
DC_RANK_OFF, DC_NRANKS_OFF, DC_LSA_RANK_OFF, DC_LSA_SIZE_OFF = 8, 12, 20, 24
DC_BYTES = 256


@flyc.kernel
def k_devcomm(out_lo: fx.Int32, out_hi: fx.Int32,
              dc_lo: fx.Int32, dc_hi: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    dc = ops.recombine(dc_lo, dc_hi)
    _store_i32(out, 0, ops.devcomm_rank(dc))
    _store_i32(out, 1, ops.devcomm_nranks(dc))
    _store_i32(out, 2, ops.devcomm_lsa_rank(dc))
    _store_i32(out, 3, ops.devcomm_lsa_size(dc))


@flyc.jit
def launch_devcomm(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                   stream: fx.Stream = fx.Stream(None)):
    k_devcomm(a, b, c, d).launch(grid=(1, 1, 1), block=(1, 1, 1),
                                 stream=stream)


def _run_devcomm(rank, nranks, lsa_rank, lsa_size):
    """Plant four values in a stub ncclDevComm and read them back."""
    host = torch.zeros(DC_BYTES // 4, dtype=torch.int32)
    host[DC_RANK_OFF // 4] = rank
    host[DC_NRANKS_OFF // 4] = nranks
    host[DC_LSA_RANK_OFF // 4] = lsa_rank
    host[DC_LSA_SIZE_OFF // 4] = lsa_size
    dc = torch.zeros(DC_BYTES // 4, dtype=torch.int32, device="cuda")
    dc.copy_(host)

    out = torch.zeros(8, dtype=torch.int32, device="cuda")
    olo, ohi = ops.split_pointer(out.data_ptr())
    dlo, dhi = ops.split_pointer(dc.data_ptr())
    launch_devcomm(fx.Int32(olo), fx.Int32(ohi), fx.Int32(dlo), fx.Int32(dhi))
    torch.cuda.synchronize()
    return [int(x) for x in out[:4].cpu()]


@needs_devcomm
@pytest.mark.parametrize(
    "values",
    [
        (3, 8, 5, 7),        # all distinct: catches any swapped pair
        (0, 1, 0, 1),        # zeros must read back as zeros, not garbage
        (7, 5, 8, 3),        # reversed: catches a hardcoded expectation
        (1, 2, 3, 4),        # adjacent values: catches an off-by-one offset
        (-1, 64, -2, 128),   # negatives: these are int, not unsigned
    ],
)
def test_devcomm_accessors(values):
    """Each accessor reads its own field, and no other.

    Distinct values per field mean a wrong offset cannot coincidentally
    produce a correct answer. The reversed and adjacent cases specifically
    defeat a test that only ever checks one magic tuple.
    """
    assert _run_devcomm(*values) == list(values)


@needs_devcomm
def test_devcomm_accessors_are_not_reading_a_fixed_offset():
    """Two different stubs must give two different answers.

    Guards the degenerate failure where every accessor returns the same
    field (or a constant) and a single-tuple test still passes.
    """
    a = _run_devcomm(3, 8, 5, 7)
    b = _run_devcomm(11, 12, 13, 14)
    assert a != b
    assert len(set(b)) == 4, f"accessors collapsed to fewer fields: {b}"


# ---------------------------------------------------------------------------
# [D] flat shim: ncclLocalReduceSumCopy_F32_P
# ---------------------------------------------------------------------------

@flyc.kernel
def k_local_rsc(src_lo: fx.Int32, src_hi: fx.Int32,
                dst_lo: fx.Int32, dst_hi: fx.Int32,
                coop_lo: fx.Int32, coop_hi: fx.Int32,
                n_src: fx.Int32, count: fx.Int32, displ: fx.Int32):
    src = ops.recombine(src_lo, src_hi)
    dst = ops.recombine(dst_lo, dst_hi)
    coop = ops.recombine(coop_lo, coop_hi)
    ops.coop_init_cta(coop)
    ops.local_reduce_sum_copy_f32(
        coop, n_src, src, fx.Uint64(fx.Uint32(displ)),
        fx.Int32(1), dst, fx.Uint64(0), fx.Uint64(fx.Uint32(count)))


@flyc.jit
def launch_local_rsc(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                     e: fx.Int32, f: fx.Int32, g: fx.Int32, h: fx.Int32,
                     i: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    k_local_rsc(a, b, c, d, e, f, g, h, i).launch(
        grid=(1, 1, 1), block=(256, 1, 1), stream=stream)


def _run_local_rsc(slab_values, count):
    """Reduce len(slab_values) slabs of `count` floats into one."""
    n_src = len(slab_values)
    # Built host-side and copied: this torch build's device-side slice-fill
    # kernel raises hipErrorInvalidKernelFile on these nodes (torch/ROCm
    # image mismatch, unrelated to RCCL).
    host = torch.zeros(n_src * count, dtype=torch.float32)
    for i, v in enumerate(slab_values):
        host[i * count:(i + 1) * count] = float(v)
    src = torch.zeros(n_src * count, dtype=torch.float32, device="cuda")
    src.copy_(host)
    dst = torch.zeros(count, dtype=torch.float32, device="cuda")
    coop = torch.zeros(8, dtype=torch.int32, device="cuda")

    slo, shi = ops.split_pointer(src.data_ptr())
    dlo, dhi = ops.split_pointer(dst.data_ptr())
    clo, chi = ops.split_pointer(coop.data_ptr())
    launch_local_rsc(fx.Int32(slo), fx.Int32(shi), fx.Int32(dlo), fx.Int32(dhi),
                     fx.Int32(clo), fx.Int32(chi), fx.Int32(n_src),
                     fx.Int32(count), fx.Int32(count))
    torch.cuda.synchronize()
    return dst.cpu()


@needs_shims
@pytest.mark.parametrize(
    "slabs,count",
    [
        ([1.0, 2.0, 3.0], 1024),     # 6.0 -- the canonical case
        ([5.0], 1024),               # single slab: a copy, not a reduction
        ([1.0, -1.0], 1024),         # sums to zero WITHOUT being untouched
        ([2.0, 4.0, 8.0, 16.0], 512),  # 30.0, four slabs
        ([0.5, 0.25], 256),          # 0.75, non-integral
        ([3.0, 3.0, 3.0], 64),       # 9.0, count below one wave64 block
    ],
)
def test_local_reduce_sum_copy_p(slabs, count):
    """A by-value entry point, reached through its flat shim.

    Note on the ``[1.0, -1.0]`` case: it sums to 0.0, which is also what an
    untouched destination holds, so **this case alone cannot distinguish a
    working shim from a no-op** -- mutation testing confirms it survives a
    nDst=0 mutant that kills every other case here. It is kept because it
    exercises signed accumulation (a shim that took absolute values, or
    summed magnitudes, would fail it), not as a liveness check. Liveness is
    established by the non-zero cases and by
    ``test_local_reduce_sum_copy_p_is_not_a_noop``.
    """
    got = _run_local_rsc(slabs, count)
    expected = float(sum(slabs))
    assert got.numel() == count
    assert got.unique().numel() == 1, (
        f"non-uniform output, got {sorted(set(got.tolist()))[:6]}"
    )
    assert abs(float(got[0]) - expected) < 1e-5, (
        f"got {float(got[0])}, expected {expected}"
    )


@needs_shims
def test_local_reduce_sum_copy_p_is_not_a_noop():
    """Explicitly exclude the degenerate pass.

    A shim that did nothing would leave dst zeroed. Reducing slabs that
    sum to a non-zero value proves the write happened; reducing a
    different set proves the value tracks the input rather than being
    constant.
    """
    a = _run_local_rsc([1.0, 2.0, 3.0], 128)
    b = _run_local_rsc([10.0, 20.0], 128)
    assert float(a[0]) == pytest.approx(6.0)
    assert float(b[0]) == pytest.approx(30.0)
    assert float(a[0]) != float(b[0])


# ---------------------------------------------------------------------------
# The fixes themselves, at the bitcode level
# ---------------------------------------------------------------------------

@needs_devcomm
def test_all_devcomm_accessors_present():
    """All ten, not just the four this module binds.

    The fix is per-symbol, so a partial application is possible and would
    otherwise go unnoticed until a consumer needed the eleventh. The six
    handle getters return a struct by value, so the bitcode exports their
    out-pointer ``_P`` forms instead.
    """
    available = _bitcode.exported_symbols()
    expected = [
        "ncclDevComm_Rank", "ncclDevComm_NRanks", "ncclDevComm_LsaRank",
        "ncclDevComm_LsaSize", "ncclDevComm_LsaBarrier_P",
        "ncclDevComm_RailGinBarrier_P", "ncclDevComm_HybridLsaBarrier_P",
        "ncclDevComm_HybridRailGinBarrier_P", "ncclDevComm_WorldGinBarrier_P",
        "ncclDevComm_LsaMultimem_P",
    ]
    missing = [s for s in expected if s not in available]
    assert not missing, f"stripped: {missing}"


@needs_devcomm
def test_session_size_getters_present():
    """Same fix, same failure mode -- these size session storage."""
    available = _bitcode.exported_symbols()
    for s in ("ncclLsaBarrierSession_C_size", "ncclGinBarrierSession_C_size",
              "ncclBarrierSession_C_size"):
        assert s in available, f"{s} stripped by globaldce"


@needs_barrier_shim
def test_no_shim_takes_a_struct_by_value():
    """The entire point of the [D] layer.

    A single ``_P`` symbol with an aggregate parameter would reintroduce
    the codegen crash for every consumer that links it.
    """
    import re
    import subprocess

    bc = _bitcode.find_bitcode()
    out = subprocess.run(
        [_bitcode._llvm_tool("llvm-dis"), str(bc), "-o", "-"],
        capture_output=True, text=True, check=True,
    ).stdout
    defines = re.findall(r"^define\s+.*$", out, re.MULTILINE)
    shims = [d for d in defines if "_P(" in d]
    assert shims, "no _P shims found at all"
    offenders = [d for d in shims if "struct." in d.split(")")[0]]
    assert not offenders, (
        f"{len(offenders)} shim(s) still take a struct by value; "
        f"first: {offenders[0][:140]}"
    )


@needs_barrier_shim
def test_byvalue_originals_still_refuse_to_slim(tmp_path):
    """The shims add a surface; they do not fix the originals.

    If this ever stops raising, the by-value entry points became
    lowerable and the [D] layer's rationale needs revisiting.
    """
    bc = _bitcode.find_bitcode()
    with pytest.raises(_bitcode.RcclBitcodeError, match="struct-by-value"):
        _bitcode.slim_bitcode(bc, ["ncclLsaBarrierSessionArrive"],
                              out=tmp_path / "byval.bc", cache=False)
