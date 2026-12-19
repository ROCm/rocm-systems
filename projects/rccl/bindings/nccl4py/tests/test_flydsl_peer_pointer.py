# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Section [A]: ``ncclGetPeerPointerTeam`` from a FlyDSL kernel.

The 20 cases below are ported verbatim from ``IRDeviceTest.A_GetPeerPointerTeam``
(``bindings/ir/test/IR_test.cpp``), including its edge cases -- max offset,
large stride, negative lsaRank, wrap-around peer.  The expected values come
from the same reference arithmetic the C++ test uses, so these assertions
check FlyDSL against RCCL's own oracle rather than against a restatement of
it.

Requires a GPU and ``librccl_device.bc``; skips cleanly without them.
"""

from __future__ import annotations

import ctypes

import pytest

torch = pytest.importorskip("torch")
flyc = pytest.importorskip("flydsl.compiler")
fx = pytest.importorskip("flydsl.expr")

from nccl.core.device.flydsl import _bitcode, ops  # noqa: E402

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"),
    pytest.mark.skipif(
        not _bitcode.has_symbols(["ncclGetPeerPointerTeam"]),
        reason="librccl_device.bc not found, or it lacks ncclGetPeerPointerTeam",
    ),
]


# ---------------------------------------------------------------------------
# Oracle: identical arithmetic to peer_delta4G()/host_peer_ptr() in
# IR_test.cpp, which in turn mirrors core__funcs.h. Deliberately written out
# rather than imported, because the point is to check the device result
# against an independent computation.
# ---------------------------------------------------------------------------

def peer_delta4g(lsa_rank, stride4g, tm_rank, tm_stride, peer):
    """The window's lsaPeerDelta4G entry for the peer, as the host fills it
    for a contiguous LSA team."""
    i = lsa_rank + (peer - tm_rank) * tm_stride
    return ctypes.c_int32(ctypes.c_int32(i).value
                          * ctypes.c_int32(stride4g).value).value


def peer_world_rank(world_rank, tm_rank, tm_stride, peer):
    """The index ncclGetPeerPointer reads lsaPeerDelta4G at."""
    return world_rank + (peer - tm_rank) * tm_stride


def host_peer_ptr(base, delta4g, offset):
    lo = base & 0xFFFFFFFF
    hi = ctypes.c_uint32((base >> 32) + ctypes.c_uint32(delta4g).value).value
    return ((hi << 32) | lo) + offset


# worldRank = tm_rank * tm_stride: the caller's own world rank, so every
# peer's world rank is >= 0.
# lsaRank, worldRank, stride4G, offset, tm_nRanks, tm_rank, tm_stride, peer
PEER_CASES = [
    (0, 0, 0, 0, 1, 0, 1, 0),
    (0, 0, 1, 64, 2, 0, 1, 1),
    (0, 1, 1, 64, 2, 1, 1, 0),
    (0, 0, 2, 128, 4, 0, 1, 3),
    (0, 0, 1, 0, 8, 0, 2, 4),
    (5, 0, 1, 0, 1, 0, 1, 0),
    (0, 0, 1, 0xDEADBEEF, 1, 0, 1, 0),
    (0, 0, 0x10, 0, 2, 0, 1, 1),
    (3, 1, 2, 512, 4, 1, 1, 2),
    (0, 0, 7, 0, 1, 0, 1, 0),
    (0, 0, 1, 0xCAFEBABE, 2, 0, 1, 1),
    (2, 1, 1, 0, 3, 1, 1, 2),
    (0, 1, 4, 0x1000, 2, 1, 1, 0),
    (1, 2, 1, 8, 4, 2, 1, 3),
    (0, 0, 15, 0x40000000, 1, 0, 1, 0),
    (4, 6, 3, 16, 8, 3, 2, 6),
    (0, 0, 0, 0xFFFFFFFF, 1, 0, 1, 0),      # max offset
    (0, 0, 0xFFFF, 0, 2, 0, 1, 1),          # large stride
    (-1, 0, 1, 0, 1, 0, 1, 0),              # negative lsaRank
    (0, 3, 1, 0, 4, 3, 1, 0),               # wrap-around peer
]

BASE = 0x100000000

# ncclWindow_vidmem field offsets, from impl/core__types.h and confirmed
# against the getelementptrs in ncclGetPeerPointerTeam's own IR body:
#   +8  lsaFlatBase (ptr), +20 worldRank (i32), +96 lsaPeerDelta4G (ptr)
# Only these three are read, so the test builds a partial window rather
# than mirroring the whole struct -- which would drift.
WIN_LSA_FLAT_BASE = 8
WIN_WORLD_RANK = 20
WIN_PEER_DELTA4G = 96
WIN_BYTES = 128

# lsaPeerDelta4G entries; every case's peer world rank is below this.
DELTA_TABLE_SIZE = 64
DELTA4G_INVALID = -2**31  # NCCL_LSA_PEER_DELTA4G_INVALID (INT_MIN)


@flyc.kernel
def k_peer_ptr(out_lo: fx.Int32, out_hi: fx.Int32,
               win_lo: fx.Int32, win_hi: fx.Int32,
               offset_lo: fx.Int32, offset_hi: fx.Int32,
               nranks: fx.Int32, rank: fx.Int32,
               stride: fx.Int32, peer: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    win = ops.recombine(win_lo, win_hi)
    offset = ops.recombine(offset_lo, offset_hi)

    res = ops.get_peer_pointer_team(win, offset, nranks, rank, stride, peer)

    # Store the 64-bit result as two 32-bit halves.
    lo = fx.Int32(fx.Uint32(fx.Uint64(res) & 0xFFFFFFFF))
    hi = fx.Int32(fx.Uint32(fx.Uint64(res) >> 32))
    _store_i32(out, 0, lo)
    _store_i32(out, 1, hi)


def _store_i32(addr, idx, val):
    ptr = ops.as_global_ptr(fx.Uint64(addr) + fx.Uint64(fx.Uint32(idx)) * 4)
    fx.generic_store(ptr, fx.Int32(val),
                     memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope="one-as")


@flyc.jit
def launch(out_lo: fx.Int32, out_hi: fx.Int32,
           win_lo: fx.Int32, win_hi: fx.Int32,
           off_lo: fx.Int32, off_hi: fx.Int32,
           nranks: fx.Int32, rank: fx.Int32,
           stride: fx.Int32, peer: fx.Int32,
           stream: fx.Stream = fx.Stream(None)):
    k_peer_ptr(out_lo, out_hi, win_lo, win_hi, off_lo, off_hi,
               nranks, rank, stride, peer).launch(
        grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


def _put_u64(host, byte_off, value):
    host[byte_off // 4] = ctypes.c_int32(value & 0xFFFFFFFF).value
    host[byte_off // 4 + 1] = ctypes.c_int32(value >> 32).value


def _make_window(world_rank, deltas):
    """Device-side partial ncclWindow_vidmem with the three read fields."""
    buf = torch.zeros(WIN_BYTES // 4, dtype=torch.int32, device="cuda")
    host = torch.zeros(WIN_BYTES // 4, dtype=torch.int32)
    _put_u64(host, WIN_LSA_FLAT_BASE, BASE)
    host[WIN_WORLD_RANK // 4] = world_rank
    _put_u64(host, WIN_PEER_DELTA4G, deltas.data_ptr())
    buf.copy_(host)
    return buf


@pytest.mark.parametrize("case", PEER_CASES, ids=range(len(PEER_CASES)))
def test_get_peer_pointer_team(case):
    lsa_rank, world_rank, stride4g, offset, nranks, rank, tm_stride, peer = case

    world = peer_world_rank(world_rank, rank, tm_stride, peer)
    assert 0 <= world < DELTA_TABLE_SIZE
    delta4g = peer_delta4g(lsa_rank, stride4g, rank, tm_stride, peer)
    deltas = torch.full((DELTA_TABLE_SIZE,), DELTA4G_INVALID, dtype=torch.int32)
    deltas[world] = delta4g
    deltas = deltas.cuda()

    win = _make_window(world_rank, deltas)
    out = torch.zeros(4, dtype=torch.int32, device="cuda")

    olo, ohi = ops.split_pointer(out.data_ptr())
    wlo, whi = ops.split_pointer(win.data_ptr())
    flo, fhi = ops.split_pointer(offset)

    launch(fx.Int32(olo), fx.Int32(ohi), fx.Int32(wlo), fx.Int32(whi),
           fx.Int32(flo), fx.Int32(fhi), fx.Int32(nranks), fx.Int32(rank),
           fx.Int32(tm_stride), fx.Int32(peer))
    torch.cuda.synchronize()

    got = (int(out[0]) & 0xFFFFFFFF) | ((int(out[1]) & 0xFFFFFFFF) << 32)
    expected = host_peer_ptr(BASE, delta4g, offset)
    assert got == expected, f"got {got:#x}, expected {expected:#x}"
