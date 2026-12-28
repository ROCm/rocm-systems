# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Tests for the ``bindings/ir`` scalar-FFI fixes.

Two symbol families exist only when RCCL is built with those fixes, so
every test here skips rather than fails against a stock build:

* the ``ncclDevComm_*`` accessors, exported with ``NCCL_IR_EXPORT``;
* the [D] ``_P`` shims, pointer-taking variants of the entry points that
  take ``ncclCoopAny`` by value.

The last section runs the shims that need no live communicator from a
FlyDSL kernel against a stand-in ``ncclDevComm``, ported from ``A3``,
``B7c``, ``B7e``, ``C1c`` and ``C2c`` in ``bindings/ir/test/IR_test.cpp``.
"""

from __future__ import annotations

import ctypes
import re

import pytest

torch = pytest.importorskip("torch")
flyc = pytest.importorskip("flydsl.compiler")
fx = pytest.importorskip("flydsl.expr")

from nccl.core.device.flydsl import COOP_ANY_BYTES, _bitcode, ops  # noqa: E402
from nccl.core.device.flydsl._ops import RCCL_DEVICE_FUNCTIONS  # noqa: E402

from _flydsl_device import have_symbols, store_i32  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)

DEVCOMM_SYMS = ["ncclDevComm_Rank", "ncclDevComm_NRanks",
                "ncclDevComm_LsaRank", "ncclDevComm_LsaSize"]
# A by-value thunk and its _P shim, both in every build with the shim layer.
BARRIER_SYMS = ["ncclLsaBarrierSessionArrive", "ncclLsaBarrierSessionArrive_P"]

_HAVE_DEVCOMM = have_symbols(DEVCOMM_SYMS)
_HAVE_BARRIER_SHIM = have_symbols(BARRIER_SYMS)

needs_devcomm = pytest.mark.skipif(
    not _HAVE_DEVCOMM,
    reason="ncclDevComm_* absent: RCCL built without the NCCL_IR_EXPORT fix",
)
needs_barrier_shim = pytest.mark.skipif(
    not _HAVE_BARRIER_SHIM,
    reason="_P shims absent: RCCL built without the [D] shim layer",
)


def _store_u64(addr, idx, val):
    """Store a 64-bit value as int32 words ``2 * idx`` and ``2 * idx + 1``."""
    v = fx.Uint64(val)
    store_i32(addr, idx * 2, fx.Int32(fx.Uint32(v & 0xFFFFFFFF)))
    store_i32(addr, idx * 2 + 1, fx.Int32(fx.Uint32(v >> 32)))


def _words(nbytes, fields, fill=0):
    """Host int32 words, ``fill`` but for ``{byte offset: (value, bytes)}``."""
    host = torch.full((nbytes // 4,), ctypes.c_int32(fill).value,
                      dtype=torch.int32)
    for off, (value, size) in fields.items():
        for i in range(size // 4):
            host[off // 4 + i] = ctypes.c_int32(value >> (32 * i)).value
    return host


def _u64(words, idx):
    """64-bit value ``idx`` of an int32 list, as ``_store_u64`` wrote it."""
    return (words[2 * idx] & 0xFFFFFFFF) | (words[2 * idx + 1] & 0xFFFFFFFF) << 32


def _halves(*tensors):
    """``fx.Int32`` lo/hi halves of each tensor's device address."""
    return [fx.Int32(h) for t in tensors for h in ops.split_pointer(t.data_ptr())]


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
    store_i32(out, 0, ops.devcomm_rank(dc))
    store_i32(out, 1, ops.devcomm_nranks(dc))
    store_i32(out, 2, ops.devcomm_lsa_rank(dc))
    store_i32(out, 3, ops.devcomm_lsa_size(dc))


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


# ---------------------------------------------------------------------------
# The fixes themselves, at the bitcode level
# ---------------------------------------------------------------------------

@needs_barrier_shim
def test_all_devcomm_accessors_present():
    """All ten, not just the four this module binds.

    Gated on the shim layer alone: every build with it exports the four
    scalar accessors too, and gating on those would skip the test exactly
    when one of them is missing.

    The fix is per-symbol, so a partial application is possible and would
    otherwise go unnoticed until a consumer needed the eleventh. The six
    handle getters return a struct by value, so the bitcode exports their
    out-pointer ``_P`` forms instead, which belong to the [D] shim layer.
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


def test_gates_raise_on_an_unusable_explicit_bitcode(monkeypatch, tmp_path):
    """A bad ``$RCCL_DEVICE_BC`` is an error; no bitcode at all is a skip."""
    monkeypatch.setenv("RCCL_DEVICE_BC", str(tmp_path / "missing.bc"))
    with pytest.raises(_bitcode.RcclBitcodeError, match=r"RCCL_DEVICE_BC"):
        have_symbols(DEVCOMM_SYMS)
    monkeypatch.delenv("RCCL_DEVICE_BC")
    monkeypatch.setenv("RCCL_HOME", str(tmp_path))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    assert not have_symbols(DEVCOMM_SYMS)


def _nonscalar_shims(ir):
    """The ``_P``/``_X`` defines in ``ir``, and those with a non-scalar parameter.

    A by-value struct can print as a named struct, an array (``[2 x i32]``), a
    literal struct, packed or not, or a ``byval`` pointer. ``_check_slim_ir``
    looks for the first only.
    """
    shims = [d for d in _bitcode._DEFINE_RE.findall(ir) if re.search(r"@\w+_[PX]\(", d)]
    scalar = re.compile(r"(i\d+|ptr|half|bfloat|float|double)\b(?!.*\bbyval\()")
    return shims, [d for d in shims
                   if not all(scalar.match(p) for p in _bitcode._params(d) if p)]


@pytest.mark.parametrize("param,ok", [
    ("i32 noundef %0", True), ("ptr noundef captures(none) %0", True),
    ("%struct.ncclTeam %0", False), ("[2 x i32] %0", False), ("{ i32, i32 } %0", False),
    ("<{ i32, i8 }> %0", False), ("ptr byval(%struct.ncclTeam) align 4 %0", False),
])
def test_nonscalar_shims_finds_every_by_value_form(param, ok):
    shims, bad = _nonscalar_shims(f"define void @ncclFoo_P(ptr %s, {param}, i32 %1) #0 {{\n")
    assert len(shims) == 1 and (not bad) == ok


@needs_barrier_shim
def test_no_shim_takes_a_struct_by_value():
    """The entire point of the [D] layer.

    A single ``_P`` symbol with an aggregate parameter would reintroduce
    the codegen crash for every consumer that links it.
    """
    shims, bad = _nonscalar_shims(_bitcode._disassemble(_bitcode.find_bitcode()))
    assert shims, "no _P/_X shims found at all"
    assert not bad, f"{len(bad)} shim(s) take a non-scalar parameter; first: {bad[0][:140]}"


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


# ---------------------------------------------------------------------------
# The _P/_X shims on a stand-in ncclDevComm
# ---------------------------------------------------------------------------
#
# IR_test.cpp builds its ncclDevComm on the stack; here it is a DC_BYTES
# device buffer holding only the fields a case reads. Offsets from
# impl/comm__types.h, checked with offsetof against an RCCL build:
DC_LSA_FLAT_BASE_OFF = 48          # resourceWindow_inlined.lsaFlatBase
DC_STRIDE4G_OFF = 56               # resourceWindow_inlined.stride4G
DC_LSA_MULTIMEM_OFF = 72           # lsaMultimem.mcBasePtr
DC_LSA_BARRIER_OFF = 80            # ncclLsaBarrierHandle {bufHandle, nBarriers}
DC_RAIL_GIN_BARRIER_OFF = 88       # ncclGinBarrierHandle {signal0, unused}
DC_HYBRID_LSA_BARRIER_OFF = 176
DC_HYBRID_RAIL_GIN_BARRIER_OFF = 184
DC_WORLD_GIN_BARRIER_OFF = 192
DC_END = DC_WORLD_GIN_BARRIER_OFF + 8
DC_GIN_CONNECTION_COUNT_OFF = 96   # uint8; ginNetDeviceTypes[0] is byte 98
DC_GIN_CONNECTION_STRIDE_OFF = 156

# ncclLsaBarrierSession_C fields B7e reads (impl/lsa_barrier__types.h),
# after the 24-byte coop and the devcomm reference.
SES_TEAM_OFF = 32                  # ncclTeam {nRanks, rank, stride}
SES_N_BARRIERS_OFF = 48            # handle.nBarriers
SES_INDEX_OFF = 52
SES_EPOCH_OFF = 72

# ncclGinBarrierSession_C fields C1c reads (impl/gin_barrier__types.h).
GSES_TEAM_OFF = 64                 # ncclTeam {nRanks, rank, stride}
GSES_HANDLE_OFF = 76               # ncclGinBarrierHandle {signal0, unused}
GSES_INDEX_OFF = 84
GSES_SIGNAL_OFF = 88

# ncclBarrierSession_C (impl/barrier__types.h): four Optionals, each a
# ``present`` bool with the session 8 bytes after it.
HSES_GIN_OFF = 24
HSES_INNER_LSA_OFF = 72
HSES_OUTER_RAIL_OFF = 160
HSES_OUTER_DENSE_OFF = 264

MO_RELAXED = 0                     # memory order, as the _P shims number it


def _needs(*names):
    """Skip unless the bitcode defines the symbols behind these ``ops``."""
    syms = [RCCL_DEVICE_FUNCTIONS[n]["symbol"] for n in names]
    return pytest.mark.skipif(not have_symbols(syms),
                              reason=f"bitcode lacks one of {syms}")


def _devcomm_stub(fields):
    return _words(DC_BYTES, fields).cuda()


def _lsa_devcomm(lsa_rank, lsa_size, flat_base, fields=()):
    """A devcomm whose world is its LSA team, as A3 and B7 build it."""
    return _devcomm_stub({DC_RANK_OFF: (lsa_rank, 4), DC_NRANKS_OFF: (lsa_size, 4),
                          DC_LSA_RANK_OFF: (lsa_rank, 4),
                          DC_LSA_SIZE_OFF: (lsa_size, 4),
                          DC_LSA_FLAT_BASE_OFF: (flat_base, 8), **dict(fields)})


# -- size getters ------------------------------------------------------------

SIZE_GETTERS = ("devcomm_sizeof", "barrier_handle_sizeof",
                "barrier_session_sizeof", "gin_barrier_session_sizeof",
                "barrier_session_c_sizeof", "gin_sizeof", "gin_alignof",
                "barrier_session_alignof", "gin_barrier_session_alignof",
                "barrier_session_c_alignof")


@flyc.kernel
def k_sizes(out_lo: fx.Int32, out_hi: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    _store_u64(out, 0, ops.devcomm_sizeof())
    _store_u64(out, 1, ops.barrier_handle_sizeof())
    _store_u64(out, 2, ops.barrier_session_sizeof())
    _store_u64(out, 3, ops.gin_barrier_session_sizeof())
    _store_u64(out, 4, ops.barrier_session_c_sizeof())
    _store_u64(out, 5, ops.gin_sizeof())
    _store_u64(out, 6, ops.gin_alignof())
    _store_u64(out, 7, ops.barrier_session_alignof())
    _store_u64(out, 8, ops.gin_barrier_session_alignof())
    _store_u64(out, 9, ops.barrier_session_c_alignof())


@flyc.jit
def launch_sizes(a: fx.Int32, b: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    k_sizes(a, b).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@pytest.fixture(scope="module")
def sizes():
    """The size getters' values, by ``ops`` name, read on the device."""
    out = torch.zeros(2 * len(SIZE_GETTERS), dtype=torch.int32, device="cuda")
    launch_sizes(*_halves(out))
    torch.cuda.synchronize()
    words = out.cpu().tolist()
    return {name: _u64(words, i) for i, name in enumerate(SIZE_GETTERS)}


@_needs(*SIZE_GETTERS)
def test_size_getters(sizes):
    """The sizes the stand-ins below rely on, and how the sizes relate.

    The stand-in devcomm must hold the whole struct and every field the
    tests plant, and B7e reads the session's epoch. An ncclBarrierSession
    holds an LSA and two GIN barrier sessions (impl/barrier__types.h).
    ncclGin_C and the sessions hold an 8-byte devcomm reference, so each is
    aligned to at least 8.
    """
    assert DC_END <= sizes["devcomm_sizeof"] <= DC_BYTES, sizes
    assert sizes["barrier_session_sizeof"] >= SES_EPOCH_OFF + 4, sizes
    assert sizes["barrier_session_c_sizeof"] >= (
        sizes["barrier_session_sizeof"] + 2 * sizes["gin_barrier_session_sizeof"]), sizes
    for name in ("gin", "barrier_session", "gin_barrier_session",
                 "barrier_session_c"):
        align = sizes[f"{name}_alignof"]
        assert align >= 8 and align & (align - 1) == 0, (name, sizes)
        assert sizes[f"{name}_sizeof"] % align == 0, (name, sizes)


# -- handle and team getters --------------------------------------------------
#
# Each out-pointer getter writes into its own 16-byte slot of a buffer
# filled with SENTINEL, so bytes past what it should write stay visible.

SENTINEL = 0x5A5A5A5A
# ops name -> (devcomm offset of the field it copies, planted value, bytes).
# The two words of each handle differ from each other and from every other
# handle's, so a getter reading a neighbour, or swapping a GIN handle's
# {signal0, unused}, gives a wrong answer.
GETTER_FIELDS = {
    "devcomm_lsa_barrier": (DC_LSA_BARRIER_OFF, 0x0000000C_0000000B, 8),
    "devcomm_hybrid_lsa_barrier": (DC_HYBRID_LSA_BARRIER_OFF, 0x0000000E_0000000D, 8),
    "devcomm_rail_gin_barrier": (DC_RAIL_GIN_BARRIER_OFF, 0x00000016_00000015, 8),
    "devcomm_hybrid_rail_gin_barrier": (DC_HYBRID_RAIL_GIN_BARRIER_OFF, 0x00000018_00000017, 8),
    "devcomm_world_gin_barrier": (DC_WORLD_GIN_BARRIER_OFF, 0x0000001A_00000019, 8),
    "devcomm_lsa_multimem": (DC_LSA_MULTIMEM_OFF, 0x12345678_9ABCDEF0, 8),
}
SLOT = {name: 16 * i for i, name in enumerate(GETTER_FIELDS)}
TEAM_SLOT = 16 * len(GETTER_FIELDS)         # world nRanks, rank, stride
GETTER_OUT_BYTES = TEAM_SLOT + 16


@flyc.kernel
def k_getters(out_lo: fx.Int32, out_hi: fx.Int32,
              dc_lo: fx.Int32, dc_hi: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    dc = ops.recombine(dc_lo, dc_hi)
    o = fx.Uint64(out)
    ops.devcomm_lsa_barrier(dc, o + SLOT["devcomm_lsa_barrier"])
    ops.devcomm_hybrid_lsa_barrier(dc, o + SLOT["devcomm_hybrid_lsa_barrier"])
    rail = o + SLOT["devcomm_rail_gin_barrier"]
    ops.devcomm_rail_gin_barrier(dc, rail, rail + 4)
    hybrid_rail = o + SLOT["devcomm_hybrid_rail_gin_barrier"]
    ops.devcomm_hybrid_rail_gin_barrier(dc, hybrid_rail, hybrid_rail + 4)
    world = o + SLOT["devcomm_world_gin_barrier"]
    ops.devcomm_world_gin_barrier(dc, world, world + 4)
    ops.devcomm_lsa_multimem(dc, o + SLOT["devcomm_lsa_multimem"])
    store_i32(out, TEAM_SLOT // 4 + 0, ops.world_nranks(dc))
    store_i32(out, TEAM_SLOT // 4 + 1, ops.world_rank(dc))
    store_i32(out, TEAM_SLOT // 4 + 2, ops.world_stride(dc))


@flyc.jit
def launch_getters(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                   stream: fx.Stream = fx.Stream(None)):
    k_getters(a, b, c, d).launch(grid=(1, 1, 1), block=(1, 1, 1),
                                 stream=stream)


@_needs(*GETTER_FIELDS, "world_nranks", "world_rank", "world_stride",
        *SIZE_GETTERS)
def test_devcomm_getters(sizes):
    """Every handle getter copies its own field of the devcomm, and no more.

    The LSA handle getters copy ``barrier_handle_sizeof()`` bytes; the GIN
    ones write ``{signal0, unused}`` through two pointers; the multimem one
    writes ``mcBasePtr``. The world team is ``{nRanks, rank, 1}``
    (``ncclTeamWorld``).
    """
    assert sizes["barrier_handle_sizeof"] == 8, sizes
    fields = {DC_RANK_OFF: (3, 4), DC_NRANKS_OFF: (8, 4)}
    fields.update({off: (value, size)
                   for off, value, size in GETTER_FIELDS.values()})
    dc = _devcomm_stub(fields)
    out = _words(GETTER_OUT_BYTES, {}, fill=SENTINEL).cuda()
    launch_getters(*_halves(out, dc))
    torch.cuda.synchronize()
    got = out.cpu().tolist()

    for name, (_, value, size) in GETTER_FIELDS.items():
        slot = got[SLOT[name] // 4:SLOT[name] // 4 + 4]
        n = size // 4
        assert _u64(slot, 0) == value, f"{name}: {_u64(slot, 0):#x} != {value:#x}"
        assert slot[n:] == [SENTINEL] * (4 - n), f"{name} wrote past {size} bytes"
    assert got[TEAM_SLOT // 4:TEAM_SLOT // 4 + 3] == [8, 3, 1], "world team"


# -- [A3] resource-buffer pointers --------------------------------------------

RES_BASE = 0x100000000

# A3's cases. In each the team's three fields differ, and every other order of
# them lands on a different LSA peer, so a wrong order returns a different
# pointer instead of reading the lsaPeerDelta4G table of the stand-in devcomm
# (which would fault).
# lsaRank, lsaSize, stride4G, handle, tm_nRanks, tm_rank, tm_stride, peer
RESBUF_CASES = [
    (3, 32, 1, 1, 5, 1, 3, 4),   # LSA peer 12; other orders: 0, 2, 4, 8, 18
    (4, 8, 2, 3, 3, 1, 2, 2),    # LSA peer 6; other orders: 2, 3, 4, 4, 7
]


@flyc.kernel
def k_resbuf(out_lo: fx.Int32, out_hi: fx.Int32,
             dc_lo: fx.Int32, dc_hi: fx.Int32, handle: fx.Int32,
             nranks: fx.Int32, rank: fx.Int32, stride: fx.Int32,
             peer: fx.Int32, lsa_peer: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    dc = ops.recombine(dc_lo, dc_hi)
    h = fx.Uint32(handle)
    _store_u64(out, 0, ops.resource_buffer_peer_pointer(dc, h, nranks, rank,
                                                        stride, peer))
    _store_u64(out, 1, ops.resource_buffer_lsa_pointer(dc, h, lsa_peer))
    _store_u64(out, 2, ops.resource_buffer_local_pointer(dc, h))


@flyc.jit
def launch_resbuf(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                  h: fx.Int32, n: fx.Int32, r: fx.Int32, s: fx.Int32,
                  p: fx.Int32, lp: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    k_resbuf(a, b, c, d, h, n, r, s, p, lp).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


def _res_ptr(lsa_rank, stride4g, handle):
    """The handle's 128-byte block in ``lsa_rank``'s part of the window."""
    delta = (lsa_rank * stride4g) & 0xFFFFFFFF
    return RES_BASE + (delta << 32) + 128 * handle


@_needs("resource_buffer_peer_pointer", "resource_buffer_lsa_pointer",
        "resource_buffer_local_pointer")
@pytest.mark.parametrize("case", RESBUF_CASES, ids=range(len(RESBUF_CASES)))
def test_resource_buffer_pointers(case):
    """A3, plus the local and LSA-peer forms on the same devcomm.

    The LSA-peer pointer at the peer's LSA rank must equal the team-peer
    pointer.
    """
    lsa_rank, lsa_size, stride4g, handle, nranks, rank, stride, peer = case
    lsa_peer = lsa_rank + (peer - rank) * stride
    assert 0 <= lsa_peer < lsa_size
    dc = _lsa_devcomm(lsa_rank, lsa_size, RES_BASE,
                      {DC_STRIDE4G_OFF: (stride4g, 4)})
    out = torch.zeros(6, dtype=torch.int32, device="cuda")
    launch_resbuf(*_halves(out, dc), *map(fx.Int32, (handle, nranks, rank,
                                                     stride, peer, lsa_peer)))
    torch.cuda.synchronize()
    got = [_u64(out.cpu().tolist(), i) for i in range(3)]
    want = [_res_ptr(lsa_peer, stride4g, handle)] * 2 + [
        _res_ptr(lsa_rank, stride4g, handle)]
    assert got == want, (f"(peer, LSA, local) pointers {[hex(p) for p in got]}, "
                         f"expected {[hex(p) for p in want]}")


# -- [B7c] / [B7e] LSA barrier session ----------------------------------------
#
# One resource block (bufHandle 0) is the barrier's state. A session reads its
# epoch from state[nBarriers + index] on Init and counts it up on every sync;
# Destroy writes it back. A one-rank team touches no peer inbox, and Init
# reads only this rank's state word, so B7e's four-rank team needs no peers.

LSA_BARRIERS = 4
LSA_INDEX = 2
LSA_EPOCH_WORD = LSA_BARRIERS + LSA_INDEX
STATE_BYTES = 128
EPOCH0 = 1000
FILL = 0xA5A5A5A5

# How k_lsa_session runs each barrier.
SYNC, ARRIVE_WAIT, ARRIVE = range(3)


def _inbox_word(nranks, owner, peer):
    """State word of ``owner``'s inbox that ``peer`` arrives in (ucInbox)."""
    return 3 * LSA_BARRIERS + LSA_INDEX * nranks + peer


@flyc.kernel
def k_lsa_session(dc_lo: fx.Int32, dc_hi: fx.Int32,
                  coop_lo: fx.Int32, coop_hi: fx.Int32,
                  handle_lo: fx.Int32, handle_hi: fx.Int32,
                  ses_lo: fx.Int32, ses_hi: fx.Int32,
                  nranks: fx.Int32, rank: fx.Int32, stride: fx.Int32,
                  n_syncs: fx.Int32, how: fx.Int32, destroy: fx.Int32):
    dc = ops.recombine(dc_lo, dc_hi)
    coop = ops.recombine(coop_lo, coop_hi)
    handle = ops.recombine(handle_lo, handle_hi)
    ses = ops.recombine(ses_lo, ses_hi)
    ops.coop_init_thread(coop)
    ops.devcomm_lsa_barrier(dc, handle)
    ops.barrier_lsa_init_h(ses, coop, dc, nranks, rank, stride, handle,
                           fx.Uint32(LSA_INDEX))
    for i in fx.range(n_syncs):
        if how == SYNC:
            ops.barrier_sync(ses, coop, fx.Int32(MO_RELAXED))
        else:
            ops.barrier_arrive(ses, coop, fx.Int32(MO_RELAXED))
            if how == ARRIVE_WAIT:
                ops.barrier_wait(ses, coop, fx.Int32(MO_RELAXED))
    if destroy != 0:
        ops.barrier_session_destroy(ses)


@flyc.jit
def launch_lsa_session(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                       e: fx.Int32, f: fx.Int32, g: fx.Int32, h: fx.Int32,
                       n: fx.Int32, r: fx.Int32, s: fx.Int32, syncs: fx.Int32,
                       how: fx.Int32, destroy: fx.Int32,
                       stream: fx.Stream = fx.Stream(None)):
    k_lsa_session(a, b, c, d, e, f, g, h, n, r, s, syncs, how, destroy).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


class _LsaSession:
    """Device storage for one thread's session, sized by the size getters."""

    def __init__(self, sizes, lsa_rank, lsa_size):
        self.state = _words(STATE_BYTES, {4 * LSA_EPOCH_WORD: (EPOCH0, 4)},
                            fill=FILL).cuda()
        # stride4G 0: every rank's resource window is this one state block.
        self.dc = _lsa_devcomm(lsa_rank, lsa_size, self.state.data_ptr(),
                               {DC_LSA_BARRIER_OFF + 4: (LSA_BARRIERS, 4)})
        self.coop = torch.zeros(COOP_ANY_BYTES // 4, dtype=torch.int32,
                                device="cuda")
        self.handle = torch.zeros(sizes["barrier_handle_sizeof"] // 4,
                                  dtype=torch.int32, device="cuda")
        self.session = torch.zeros(sizes["barrier_session_sizeof"] // 4,
                                   dtype=torch.int32, device="cuda")

    def run(self, team, n_syncs, how, destroy):
        launch_lsa_session(*_halves(self.dc, self.coop, self.handle, self.session),
                           *map(fx.Int32, (*team, n_syncs, how, destroy)))
        torch.cuda.synchronize()


LSA_SESSION_OPS = ("coop_init_thread", "devcomm_lsa_barrier",
                   "barrier_lsa_init_h", "barrier_arrive", "barrier_wait",
                   "barrier_sync", "barrier_session_destroy", *SIZE_GETTERS)


@_needs(*LSA_SESSION_OPS)
@pytest.mark.parametrize("how", [SYNC, ARRIVE_WAIT], ids=["sync", "arrive_wait"])
def test_lsa_barrier_session_destroy_persists_epoch(sizes, how):
    """B7c: Destroy persists the epoch the next session starts from.

    The handle comes from the devcomm through ``devcomm_lsa_barrier``.
    ``arrive_wait`` runs each sync as an Arrive and a Wait. A one-rank team
    has no peer to signal, so this checks the epoch only; the signals are
    ``test_lsa_barrier_arrive_signals_the_peer``'s.
    """
    s = _LsaSession(sizes, lsa_rank=0, lsa_size=1)
    fill = ctypes.c_int32(FILL).value
    steps = [
        (3, False, EPOCH0, "Init and 3 syncs without Destroy leave the state word"),
        (3, True, EPOCH0 + 3, "Destroy persists the epoch after 3 syncs"),
        (2, True, EPOCH0 + 5, "the next session starts from the persisted epoch"),
    ]
    for n_syncs, destroy, epoch, what in steps:
        s.run((1, 0, 1), n_syncs, how, int(destroy))
        state = s.state.cpu().tolist()
        assert state[LSA_EPOCH_WORD] == epoch, what
        changed = [w for w, v in enumerate(state)
                   if w != LSA_EPOCH_WORD and v != fill]
        assert not changed, f"{what}: state words {changed} changed"


@_needs(*LSA_SESSION_OPS)
def test_lsa_barrier_arrive_signals_the_peer(sizes):
    """Arrive stores epoch + 1 in the peer's inbox; Wait reads this rank's own.

    Rank 0 of two, and both ranks' windows are the one state block. Rank 1's
    arrival is planted before the launch, so Wait returns at once. Arrive
    runs alone first: only the peer's inbox word may change.
    """
    s = _LsaSession(sizes, lsa_rank=0, lsa_size=2)
    to_peer = _inbox_word(2, owner=1, peer=0)
    from_peer = _inbox_word(2, owner=0, peer=1)
    s.state[from_peer] = EPOCH0 + 1
    want = s.state.cpu().tolist()

    s.run((2, 0, 1), n_syncs=1, how=ARRIVE, destroy=0)
    want[to_peer] = EPOCH0 + 1
    assert s.state.cpu().tolist() == want, "Arrive alone"

    s.state[to_peer] = 0
    s.run((2, 0, 1), n_syncs=1, how=ARRIVE_WAIT, destroy=1)
    want[LSA_EPOCH_WORD] = EPOCH0 + 1
    assert s.state.cpu().tolist() == want, "Arrive, Wait and Destroy"


@_needs(*LSA_SESSION_OPS)
def test_lsa_barrier_session_init_h_team_order(sizes):
    """B7e: InitH_P keeps the team's {nRanks, rank, stride} order.

    The three fields differ, so a swap shows in the session's team, and the
    epoch it read shows the handle and index arrived.
    """
    s = _LsaSession(sizes, lsa_rank=1, lsa_size=4)
    s.run((4, 1, 2), n_syncs=0, how=SYNC, destroy=0)
    got = s.session.cpu().tolist()
    assert got[SES_TEAM_OFF // 4:SES_TEAM_OFF // 4 + 3] == [4, 1, 2], "team"
    assert got[SES_N_BARRIERS_OFF // 4] == LSA_BARRIERS, "handle.nBarriers"
    assert got[SES_INDEX_OFF // 4] == LSA_INDEX, "index"
    assert got[SES_EPOCH_OFF // 4] == EPOCH0, "epoch read from state[nBarriers + index]"


# -- [C1c] / [C2c] GIN and composite barrier sessions --------------------------
#
# Init needs only the devcomm's GIN connection fields, no network: the proxy
# backend, whose barrier owns one signal slot per rank of the team, so a
# session's first signal is signal0 + index * nRanks. A sync or a put does need
# a live network, and is not run here.

NCCL_NET_DEVICE_GIN_PROXY = 2      # net_device.h

GIN_TEAM = (5, 2, 3)               # nRanks, rank, stride
GIN_HANDLE = (40, 9)               # signal0, unused
GIN_INDEX = 1

INNER_TEAM = (4, 1, 2)
OUTER_TEAM = (6, 3, 5)
OUTER_HANDLE = (100, 7)


def _gin_devcomm(nranks, rank, lsa_size, lsa_rank, flat_base=0):
    """A devcomm with one proxy GIN connection, as ``ginStandInComm`` makes it."""
    return _devcomm_stub({
        DC_RANK_OFF: (rank, 4), DC_NRANKS_OFF: (nranks, 4),
        DC_LSA_RANK_OFF: (lsa_rank, 4), DC_LSA_SIZE_OFF: (lsa_size, 4),
        DC_LSA_FLAT_BASE_OFF: (flat_base, 8),
        DC_GIN_CONNECTION_COUNT_OFF: (1 | NCCL_NET_DEVICE_GIN_PROXY << 16, 4),
        DC_GIN_CONNECTION_STRIDE_OFF: (1, 4)})


def _gin_storage(sizes, session):
    """Zeroed storage for a coop, an ncclGin_C and the named session."""
    return [torch.zeros(n // 4, dtype=torch.int32, device="cuda")
            for n in (COOP_ANY_BYTES, sizes["gin_sizeof"], sizes[f"{session}_sizeof"])]


@flyc.kernel
def k_gin_session(dc_lo: fx.Int32, dc_hi: fx.Int32,
                  coop_lo: fx.Int32, coop_hi: fx.Int32,
                  net_lo: fx.Int32, net_hi: fx.Int32,
                  ses_lo: fx.Int32, ses_hi: fx.Int32):
    dc = ops.recombine(dc_lo, dc_hi)
    coop = ops.recombine(coop_lo, coop_hi)
    net = ops.recombine(net_lo, net_hi)
    ops.coop_init_thread(coop)
    ops.gin_init(net, ops.gin_backend_mask_all(), dc, fx.Int32(0))
    ops.gin_barrier_init(ops.recombine(ses_lo, ses_hi), coop, net,
                         *map(fx.Int32, GIN_TEAM), *map(fx.Uint32, GIN_HANDLE),
                         fx.Uint32(GIN_INDEX))


@flyc.jit
def launch_gin_session(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                       e: fx.Int32, f: fx.Int32, g: fx.Int32, h: fx.Int32,
                       stream: fx.Stream = fx.Stream(None)):
    k_gin_session(a, b, c, d, e, f, g, h).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@_needs("coop_init_thread", "gin_backend_mask_all", "gin_init",
        "gin_barrier_init", *SIZE_GETTERS)
def test_gin_barrier_session_init_team_order(sizes):
    """C1c: Init_P keeps the order of the team's and the handle's fields.

    All of them differ, so a swap shows in the session; the first signal
    shows the handle and index arrived.
    """
    dc = _gin_devcomm(nranks=8, rank=2, lsa_size=1, lsa_rank=0)
    coop, net, session = _gin_storage(sizes, "gin_barrier_session")
    launch_gin_session(*_halves(dc, coop, net, session))
    torch.cuda.synchronize()
    got = session.cpu().tolist()
    assert tuple(got[GSES_TEAM_OFF // 4:GSES_TEAM_OFF // 4 + 3]) == GIN_TEAM, "team"
    assert tuple(got[GSES_HANDLE_OFF // 4:GSES_HANDLE_OFF // 4 + 2]) == GIN_HANDLE, "handle"
    assert got[GSES_INDEX_OFF // 4] == GIN_INDEX, "index"
    assert got[GSES_SIGNAL_OFF // 4] == GIN_HANDLE[0] + GIN_INDEX * GIN_TEAM[0], "signal"


@flyc.kernel
def k_hybrid_session(dc_lo: fx.Int32, dc_hi: fx.Int32,
                     coop_lo: fx.Int32, coop_hi: fx.Int32,
                     net_lo: fx.Int32, net_hi: fx.Int32,
                     ses_lo: fx.Int32, ses_hi: fx.Int32,
                     handle_lo: fx.Int32, handle_hi: fx.Int32, destroy: fx.Int32):
    dc = ops.recombine(dc_lo, dc_hi)
    coop = ops.recombine(coop_lo, coop_hi)
    net = ops.recombine(net_lo, net_hi)
    ses = ops.recombine(ses_lo, ses_hi)
    if destroy != 0:
        ops.hybrid_barrier_destroy(ses)
    else:
        ops.coop_init_thread(coop)
        ops.gin_init(net, ops.gin_backend_mask_all(), dc, fx.Int32(0))
        ops.hybrid_barrier_init(ses, coop, *map(fx.Int32, INNER_TEAM),
                                *map(fx.Int32, OUTER_TEAM), net,
                                ops.recombine(handle_lo, handle_hi),
                                *map(fx.Uint32, OUTER_HANDLE), fx.Uint32(LSA_INDEX))


@flyc.jit
def launch_hybrid_session(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                          e: fx.Int32, f: fx.Int32, g: fx.Int32, h: fx.Int32,
                          i: fx.Int32, j: fx.Int32, destroy: fx.Int32,
                          stream: fx.Stream = fx.Stream(None)):
    k_hybrid_session(a, b, c, d, e, f, g, h, i, j, destroy).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@_needs("coop_init_thread", "gin_backend_mask_all", "gin_init",
        "hybrid_barrier_init", "hybrid_barrier_destroy", *SIZE_GETTERS)
def test_hybrid_barrier_session_init_team_order(sizes):
    """C2c: Init_P keeps the inner and outer teams apart and in order.

    The six team fields all differ. The inner LSA session reads its epoch
    through the inner handle, as in B7e, and Init_P builds no dense GIN
    barrier. Destroy then writes the inner epoch back: it is changed in the
    session first, so the state word shows the write.
    """
    state = _words(STATE_BYTES, {4 * LSA_EPOCH_WORD: (EPOCH0, 4)}, fill=FILL).cuda()
    dc = _gin_devcomm(nranks=24, rank=13, lsa_size=4, lsa_rank=1,
                      flat_base=state.data_ptr())
    handle = _words(sizes["barrier_handle_sizeof"], {4: (LSA_BARRIERS, 4)}).cuda()
    coop, net, session = _gin_storage(sizes, "barrier_session_c")
    args = _halves(dc, coop, net, session, handle)
    launch_hybrid_session(*args, fx.Int32(0))
    torch.cuda.synchronize()
    got = session.cpu().tolist()
    inner = got[(HSES_INNER_LSA_OFF + 8) // 4:]
    outer = got[(HSES_OUTER_RAIL_OFF + 8) // 4:]
    assert tuple(inner[SES_TEAM_OFF // 4:SES_TEAM_OFF // 4 + 3]) == INNER_TEAM, "inner team"
    assert inner[SES_INDEX_OFF // 4] == LSA_INDEX, "inner index"
    assert inner[SES_EPOCH_OFF // 4] == EPOCH0, "inner epoch"
    assert tuple(outer[GSES_TEAM_OFF // 4:GSES_TEAM_OFF // 4 + 3]) == OUTER_TEAM, "outer team"
    assert tuple(outer[GSES_HANDLE_OFF // 4:GSES_HANDLE_OFF // 4 + 2]) == OUTER_HANDLE, (
        "outer handle")
    assert outer[GSES_INDEX_OFF // 4] == LSA_INDEX, "outer index"
    assert outer[GSES_SIGNAL_OFF // 4] == OUTER_HANDLE[0] + LSA_INDEX * OUTER_TEAM[0], (
        "outer signal")
    present = [got[off // 4] & 0xFF for off in (HSES_GIN_OFF, HSES_INNER_LSA_OFF,
                                                HSES_OUTER_RAIL_OFF, HSES_OUTER_DENSE_OFF)]
    assert present == [1, 1, 1, 0], "GIN, inner LSA, outer rail and dense GIN present"

    session[(HSES_INNER_LSA_OFF + 8 + SES_EPOCH_OFF) // 4] = EPOCH0 + 7
    launch_hybrid_session(*args, fx.Int32(1))
    torch.cuda.synchronize()
    assert int(state[LSA_EPOCH_WORD]) == EPOCH0 + 7, "Destroy persists the inner epoch"
