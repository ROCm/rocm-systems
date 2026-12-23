# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Section [B]: cooperative groups from a FlyDSL kernel.

Ported from ``IRDeviceTest.B1``--``B6`` (``bindings/ir/test/IR_test.cpp``),
including its sparse / single-bit / upper-lane masks and 1-/2-warp spans.
Expected values come from the same formulas the C++ oracle uses.

This is where FlyDSL's wave/lane model has to agree with RCCL's coop
structs; if the ABI mismatches anywhere, it mismatches here.

Two things the C++ test teaches that apply verbatim:

* ``ncclCoopAnyInitWarpSpan`` takes a ``barrierLds`` pointer.  For
  size/rank/num_threads queries it may be null, but ``ncclCoopSync`` needs
  real LDS, and the *kernel* must own it so the backend sizes it into that
  kernel's group segment.  FlyDSL cannot currently declare LDS for a
  foreign callee, so the WarpSpan sync case is skipped rather than faked.

* Indexing stores by ``threadIdx.x`` directly after vtable dispatch hits a
  ROCm 7.x codegen bug (a missing ``s_waitcnt`` before the store, which
  faults on a stale SGPR base).  The C++ test works around it with a full
  ``blockIdx.x * blockDim.x + threadIdx.x``; we compute the address the
  same way.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
flyc = pytest.importorskip("flydsl.compiler")
fx = pytest.importorskip("flydsl.expr")

from flydsl._mlir import ir  # noqa: E402
from flydsl._mlir.dialects import llvm as _llvm  # noqa: E402

from nccl.core.device.flydsl import COOP_ANY_BYTES, _bitcode, ops  # noqa: E402

COOP_SYMS = ["ncclCoopAnyInitThread", "ncclCoopAnyInitWarp",
             "ncclCoopAnyInitLanes", "ncclCoopAnyInitWarpSpan",
             "ncclCoopAnyInitCta", "ncclCoopThreadRank", "ncclCoopSize",
             "ncclCoopNumThreads", "ncclCoopSync"]

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"),
    pytest.mark.skipif(
        not _bitcode.has_symbols(COOP_SYMS),
        reason="librccl_device.bc not found, or it lacks the coop entry points",
    ),
]

#: Every expectation below is derived from the wave size, as IR_test.cpp
#: derives it from warpSize: 64 on gfx9, 32 on gfx12.
WARP = (torch.cuda.get_device_properties(0).warp_size
        if torch.cuda.is_available() else 64)


def _coop_scratch(n_threads):
    """Per-thread ncclCoopAny storage. Never mirrors the layout, only the size."""
    return torch.zeros(COOP_ANY_BYTES * n_threads // 4 + 8,
                       dtype=torch.int32, device="cuda")


def _store_i32(addr, idx, val):
    ptr = ops.as_global_ptr(fx.Uint64(addr) + fx.Uint64(fx.Uint32(idx)) * 4)
    fx.generic_store(ptr, fx.Int32(val),
                     memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope="one-as")


def _load_i32(addr, idx):
    ptr = ops.as_global_ptr(fx.Uint64(addr) + fx.Uint64(fx.Uint32(idx)) * 4)
    return fx.generic_load(ptr, dtype=fx.Int32,
                           memory_order=fx.AtomicOrdering.Monotonic,
                           syncscope="one-as")


#: Steady-counter ticks wave 0 spins before the CTA sync: ~1 ms at 100 MHz,
#: as B7d in IR_test.cpp waits.
SPIN_TICKS = 100_000


def _clock():
    """Constant-rate device counter (s_memrealtime on gfx9)."""
    i64 = ir.IntegerType.get_signless(64)
    return fx.Uint64(_llvm.call_intrinsic(i64, "llvm.readsteadycounter", [], [], []))


def _tid():
    """Full 64-bit tid, per the codegen-bug workaround in IR_test.cpp.

    ``block_idx``/``block_dim``/``thread_idx`` are ``Tuple3D`` values, not
    callables -- index them rather than calling them.
    """
    bx, _, _ = fx.block_idx
    bdx, _, _ = fx.block_dim
    tx, _, _ = fx.thread_idx
    return fx.Int32(bx * bdx + tx)


# ---------------------------------------------------------------------------
# Kernels: one per init type. Each writes (size, rank, num_threads) per thread.
# ---------------------------------------------------------------------------

def _make_query_kernel(init_name, extra_args=0):
    """Build a query kernel for one coop init function."""
    init = getattr(ops, init_name)

    if extra_args == 0:
        @flyc.kernel
        def k(out_lo: fx.Int32, out_hi: fx.Int32,
              scr_lo: fx.Int32, scr_hi: fx.Int32):
            out = ops.recombine(out_lo, out_hi)
            scr = ops.recombine(scr_lo, scr_hi)
            t = _tid()
            coop = fx.Uint64(scr) + fx.Uint64(fx.Uint32(t)) * COOP_ANY_BYTES
            init(coop)
            _store_i32(out, t * 3 + 0, ops.coop_size(coop))
            _store_i32(out, t * 3 + 1, ops.coop_thread_rank(coop))
            _store_i32(out, t * 3 + 2, ops.coop_num_threads(coop))
        return k
    raise NotImplementedError


def _run_query(kernel, n_threads, scratch):
    out = torch.zeros(n_threads * 3, dtype=torch.int32, device="cuda")
    olo, ohi = ops.split_pointer(out.data_ptr())
    slo, shi = ops.split_pointer(scratch.data_ptr())

    @flyc.jit
    def launch(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):
        kernel(a, b, c, d).launch(grid=(1, 1, 1),
                                  block=(n_threads, 1, 1), stream=stream)

    launch(fx.Int32(olo), fx.Int32(ohi), fx.Int32(slo), fx.Int32(shi))
    torch.cuda.synchronize()
    h = out.cpu().tolist()
    return [(h[i * 3], h[i * 3 + 1], h[i * 3 + 2]) for i in range(n_threads)]


def _check(results, exp_size, exp_rank):
    """size/num_threads always checked; exp_rank may return None to skip."""
    for t, (size, rank, nthreads) in enumerate(results):
        assert size == exp_size(t), f"tid={t}: size {size} != {exp_size(t)}"
        assert nthreads == size, f"tid={t}: num_threads {nthreads} != size {size}"
        er = exp_rank(t)
        if er is not None:
            assert rank == er, f"tid={t}: rank {rank} != {er}"


# ---------------------------------------------------------------------------
# [B1] ncclCoopAnyInitThread -- every thread is its own singleton group
# ---------------------------------------------------------------------------

def test_b1_coop_init_thread():
    k = _make_query_kernel("coop_init_thread")
    scr = _coop_scratch(WARP)
    _check(_run_query(k, WARP, scr), lambda t: 1, lambda t: 0)


# ---------------------------------------------------------------------------
# [B2] ncclCoopAnyInitWarp
# ---------------------------------------------------------------------------

def test_b2_coop_init_warp():
    k = _make_query_kernel("coop_init_warp")
    scr = _coop_scratch(WARP)
    _check(_run_query(k, WARP, scr), lambda t: WARP, lambda t: t % WARP)


# ---------------------------------------------------------------------------
# [B3] ncclCoopAnyInitLanes -- mask variants
# ---------------------------------------------------------------------------

def _lane_rank_in_mask(mask, t):
    """In-group rank, or None when the thread is not in the mask."""
    if not ((mask >> t) & 1):
        return None
    return bin(mask & ((1 << t) - 1)).count("1")


@flyc.kernel
def k_lanes(out_lo: fx.Int32, out_hi: fx.Int32,
            scr_lo: fx.Int32, scr_hi: fx.Int32,
            mask_lo: fx.Int32, mask_hi: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    scr = ops.recombine(scr_lo, scr_hi)
    mask = ops.recombine(mask_lo, mask_hi)
    t = _tid()
    coop = fx.Uint64(scr) + fx.Uint64(fx.Uint32(t)) * COOP_ANY_BYTES
    ops.coop_init_lanes(coop, mask)
    _store_i32(out, t * 3 + 0, ops.coop_size(coop))
    _store_i32(out, t * 3 + 1, ops.coop_thread_rank(coop))
    _store_i32(out, t * 3 + 2, ops.coop_num_threads(coop))


@flyc.jit
def launch_lanes(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
                 e: fx.Int32, f: fx.Int32, n: fx.Int32 = WARP,
                 stream: fx.Stream = fx.Stream(None)):
    k_lanes(a, b, c, d, e, f).launch(grid=(1, 1, 1), block=(n, 1, 1),
                                     stream=stream)


def _run_lanes(mask, n_threads=WARP):
    scr = _coop_scratch(n_threads)
    out = torch.zeros(n_threads * 3, dtype=torch.int32, device="cuda")
    olo, ohi = ops.split_pointer(out.data_ptr())
    slo, shi = ops.split_pointer(scr.data_ptr())
    mlo, mhi = ops.split_pointer(mask)
    launch_lanes(fx.Int32(olo), fx.Int32(ohi), fx.Int32(slo), fx.Int32(shi),
                 fx.Int32(mlo), fx.Int32(mhi), n=n_threads)
    torch.cuda.synchronize()
    h = out.cpu().tolist()
    return [(h[i * 3], h[i * 3 + 1], h[i * 3 + 2]) for i in range(n_threads)]


MASKS = {
    "full": (1 << 64) - 1,
    "sparse": 0x15,            # bits 0, 2, 4 -- same as B3b
    "single_bit": 0x1,         # same as B3c
    "upper_lane": 1 << 63,     # same as B3d
}


@pytest.mark.parametrize("name", sorted(MASKS))
def test_b3_coop_init_lanes(name):
    """Mask variants, with the SAME rank expectations as the C++ oracle.

    Critical: ``nccl::utility::lanemask_lt()`` is still **32-bit** on AMD
    wave64 (``hip_compat.h`` returns ``0xFFFFFFFF`` for any lane >= 32), so
    ``thread_rank()`` is not the lane index for the upper half of the wave.
    B3a in IR_test.cpp skips the rank of lanes ``t >= 32`` under the full
    mask for exactly this reason, and the bitcode agrees -- LLVM proved the
    return range of ``thread_rank<ncclCoopLanes>`` is ``range(i32 0, 33)``,
    i.e. it can never exceed 32 regardless of lane.  Under the other masks
    the upper lanes' ranks are still exact: lane 63 alone in ``upper_lane``
    has rank 0.

    Asserting true 64-lane ranks here would be asserting a feature RCCL
    does not currently have on AMD. See ``test_b3_upper_lane_rank_is_
    capped_on_wave64``, which pins the limitation deliberately, for this
    mask and for B3e's.

    ``size()`` and ``num_threads()`` are the mask's popcount on every lane,
    members or not, so both are checked on all of them; the rank only on
    members.
    """
    if name == "upper_lane" and WARP < 64:
        pytest.skip("requires a 64-lane wave")
    mask = MASKS[name]
    popcount = bin(mask & ((1 << WARP) - 1)).count("1")

    def exp_rank(t):
        if name == "full" and WARP >= 64 and t >= 32:
            return None  # 32-bit lanemask_lt; see docstring
        return _lane_rank_in_mask(mask, t)

    _check(_run_lanes(mask), lambda t: popcount, exp_rank)


UPPER_HALF = 0xFFFFFFFF00000000   # B3e's mask


@pytest.mark.parametrize("mask,rank", [(MASKS["full"], 32), (UPPER_HALF, 0)],
                         ids=["full", "upper_half"])
def test_b3_upper_lane_rank_is_capped_on_wave64(mask, rank):
    """Pin the 32-bit-lanemask limitation rather than leaving it implicit.

    This asserts the CURRENT AMD behavior, not the desirable one. Lanes 32
    to 63 all get ``popc(mask & 0xFFFFFFFF)``: 32 under the full mask, and 0
    under B3e's upper-half mask, where every member is in lanes 32 to 63 --
    so code that gates on ``thread_rank() == 0`` runs on all 32 of them.
    If RCCL widens ``nccl_lanemask_lt`` to 64 bits, this test fails: then
    remove the ``t >= 32`` skip in ``test_b3_coop_init_lanes`` and check
    the members' ranks in ``test_b3_ignores_nonexistent_lanes``.
    """
    if WARP < 64:
        pytest.skip("requires a 64-lane wave")
    results = _run_lanes(mask)
    ranks_upper = [results[t][1] for t in range(32, 64)]
    assert ranks_upper == [rank] * 32, (
        f"thread_rank of lanes 32-63 is {ranks_upper}, not {rank} each -- "
        "lanemask_lt may have been widened to 64-bit; see this test's docstring."
    )


def test_b3_ignores_nonexistent_lanes():
    """Ported from B3e: mask 0xffffffff00000000, expected size 32 on wave64.

    On wave64 the upper-half bits survive ``ncclCoopLaneWindow`` masking, so
    the group is the 32 upper lanes -- not 64, and not 0.  On wave32 the
    window is the low 32 bits, so the group is empty.  The members' ranks
    on wave64 are pinned by ``test_b3_upper_lane_rank_is_capped_on_wave64``.
    """
    expected = 32 if WARP > 32 else 0
    _check(_run_lanes(UPPER_HALF), lambda t: expected, lambda t: None)


# ---------------------------------------------------------------------------
# [B4] ncclCoopAnyInitWarpSpan -- data-only (null barrierLds)
# ---------------------------------------------------------------------------

@flyc.kernel
def k_warp_span(out_lo: fx.Int32, out_hi: fx.Int32,
                scr_lo: fx.Int32, scr_hi: fx.Int32,
                warp0: fx.Int32, n_warps: fx.Int32, span_id: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    scr = ops.recombine(scr_lo, scr_hi)
    t = _tid()
    coop = fx.Uint64(scr) + fx.Uint64(fx.Uint32(t)) * COOP_ANY_BYTES
    # barrierLds = 0: legal for size/rank/num_threads, NOT for coop_sync.
    ops.coop_init_warp_span(coop, warp0, n_warps, span_id, fx.Uint64(0))
    _store_i32(out, t * 3 + 0, ops.coop_size(coop))
    _store_i32(out, t * 3 + 1, ops.coop_thread_rank(coop))
    _store_i32(out, t * 3 + 2, ops.coop_num_threads(coop))


@pytest.mark.parametrize("n_warps", [1, 2])
def test_b4_warp_span_query(n_warps):
    n = WARP * n_warps
    scr = _coop_scratch(n)
    out = torch.zeros(n * 3, dtype=torch.int32, device="cuda")
    olo, ohi = ops.split_pointer(out.data_ptr())
    slo, shi = ops.split_pointer(scr.data_ptr())

    @flyc.jit
    def launch(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
               stream: fx.Stream = fx.Stream(None)):
        k_warp_span(a, b, c, d, fx.Int32(0), fx.Int32(n_warps),
                    fx.Int32(0)).launch(grid=(1, 1, 1), block=(n, 1, 1),
                                        stream=stream)

    launch(fx.Int32(olo), fx.Int32(ohi), fx.Int32(slo), fx.Int32(shi))
    torch.cuda.synchronize()
    h = out.cpu().tolist()
    results = [(h[i * 3], h[i * 3 + 1], h[i * 3 + 2]) for i in range(n)]
    _check(results, lambda t: n, lambda t: t)


# ---------------------------------------------------------------------------
# [B5] ncclCoopAnyInitCta
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block", [WARP, WARP * 2])
def test_b5_coop_init_cta(block):
    k = _make_query_kernel("coop_init_cta")
    scr = _coop_scratch(block)
    _check(_run_query(k, block, scr), lambda t: block, lambda t: t)


# ---------------------------------------------------------------------------
# [B6] ncclCoopSync -- every thread writes 1 after syncing
# ---------------------------------------------------------------------------

def _make_sync_kernel(init_name):
    init = getattr(ops, init_name)
    if init_name == "coop_init_lanes":
        def init_coop(coop, mask):
            init(coop, mask)
    else:
        def init_coop(coop, mask):
            init(coop)

    @flyc.kernel
    def k(out_lo: fx.Int32, out_hi: fx.Int32,
          scr_lo: fx.Int32, scr_hi: fx.Int32,
          mask_lo: fx.Int32, mask_hi: fx.Int32):
        out = ops.recombine(out_lo, out_hi)
        scr = ops.recombine(scr_lo, scr_hi)
        t = _tid()
        coop = fx.Uint64(scr) + fx.Uint64(fx.Uint32(t)) * COOP_ANY_BYTES
        init_coop(coop, ops.recombine(mask_lo, mask_hi))
        ops.coop_sync(coop)
        _store_i32(out, t, fx.Int32(1))
    return k


@pytest.mark.parametrize(
    "init_name", ["coop_init_thread", "coop_init_warp", "coop_init_lanes"])
def test_b6_coop_sync(init_name):
    """Completion check: a hung sync shows up as a slot still zero.

    Lanes runs with the full mask, as B6 in IR_test.cpp does; it is the
    one sync that hands the caller's mask to ``__syncwarp``. These three
    span one wave, which runs in lockstep, so only completion is checked;
    ``test_b6_coop_sync_cta_orders_waves`` covers the CTA sync.
    """
    n = WARP
    k = _make_sync_kernel(init_name)
    scr = _coop_scratch(n)
    out = torch.zeros(n, dtype=torch.int32, device="cuda")
    olo, ohi = ops.split_pointer(out.data_ptr())
    slo, shi = ops.split_pointer(scr.data_ptr())
    mlo, mhi = ops.split_pointer(MASKS["full"])

    @flyc.jit
    def launch(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
               e: fx.Int32, f: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        k(a, b, c, d, e, f).launch(grid=(1, 1, 1), block=(n, 1, 1),
                                   stream=stream)

    launch(fx.Int32(olo), fx.Int32(ohi), fx.Int32(slo), fx.Int32(shi),
           fx.Int32(mlo), fx.Int32(mhi))
    torch.cuda.synchronize()
    assert out.cpu().tolist() == [1] * n


@flyc.kernel
def k_cta_sync_order(out_lo: fx.Int32, out_hi: fx.Int32,
                     scr_lo: fx.Int32, scr_hi: fx.Int32,
                     flag_lo: fx.Int32, flag_hi: fx.Int32):
    out = ops.recombine(out_lo, out_hi)
    scr = ops.recombine(scr_lo, scr_hi)
    flags = ops.recombine(flag_lo, flag_hi)
    t = _tid()
    coop = fx.Uint64(scr) + fx.Uint64(fx.Uint32(t)) * COOP_ANY_BYTES
    ops.coop_init_cta(coop)
    if t < WARP:
        t0 = _clock()
        now = t0
        while (now - t0) < fx.Uint64(SPIN_TICKS):
            now = _clock()
        _store_i32(flags, t, fx.Int32(1))
    ops.coop_sync(coop)
    if t < WARP:
        _store_i32(out, t, fx.Int32(1))
    else:
        _store_i32(out, t, _load_i32(flags, t - WARP))


def test_b6_coop_sync_cta_orders_waves():
    """The CTA sync orders one wave's stores before another wave's loads.

    Two waves, as B6 runs the CTA sync with 128 threads. Wave 0 spins
    first, as in B7d, then each lane sets its flag before the sync; each
    lane of wave 1 reads the matching flag after it. A sync that did not
    wait would let wave 1 read the flags before wave 0 set them.
    """
    n = 2 * WARP
    scr = _coop_scratch(n)
    out = torch.zeros(n, dtype=torch.int32, device="cuda")
    flags = torch.zeros(WARP, dtype=torch.int32, device="cuda")
    olo, ohi = ops.split_pointer(out.data_ptr())
    slo, shi = ops.split_pointer(scr.data_ptr())
    flo, fhi = ops.split_pointer(flags.data_ptr())

    @flyc.jit
    def launch(a: fx.Int32, b: fx.Int32, c: fx.Int32, d: fx.Int32,
               e: fx.Int32, f: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        k_cta_sync_order(a, b, c, d, e, f).launch(
            grid=(1, 1, 1), block=(n, 1, 1), stream=stream)

    launch(fx.Int32(olo), fx.Int32(ohi), fx.Int32(slo), fx.Int32(shi),
           fx.Int32(flo), fx.Int32(fhi))
    torch.cuda.synchronize()
    got = out.cpu().tolist()
    assert got[:WARP] == [1] * WARP, "wave 0 did not finish the sync"
    stale = got[WARP:].count(0)
    assert got[WARP:] == [1] * WARP, (
        f"{stale} of {WARP} wave-1 lanes read their flag before wave 0 set it")


@pytest.mark.skip(
    reason="ncclCoopAnyInitWarpSpan's barrierLds must be owned by the calling "
           "kernel so the backend sizes it into that kernel's group segment; "
           "FlyDSL cannot currently declare LDS for a foreign callee. "
           "The data-only WarpSpan path (null barrierLds) is covered by "
           "test_b4_warp_span_query."
)
def test_b6_coop_sync_warp_span():
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Negative: the symbols we deliberately do not bind
# ---------------------------------------------------------------------------

def test_byvalue_symbols_are_not_bound(tmp_path):
    """Binding a by-value entry point would crash codegen, so it must not happen.

    Guards against someone adding a row to RCCL_DEVICE_FUNCTIONS for a
    ReduceCopy/Multimem/BarrierSession entry point without the
    monomorphized shim it needs. A bare ``ncclLsaReduceSum_F32`` is
    forbidden; ``ncclLsaReduceSum_F32_P`` is the supported way to reach the
    same operation.

    Checked against the signatures in the bitcode rather than the names:
    ``slim_bitcode`` refuses to keep any struct-by-value parameter.
    """
    from nccl.core.device.flydsl import SYMBOLS

    bc = _bitcode.find_bitcode()
    bound = sorted(set(SYMBOLS) & _bitcode.exported_symbols(bc))
    _bitcode.slim_bitcode(bc, bound, out=tmp_path / "slim.bc", cache=False)


@pytest.mark.skipif(
    not _bitcode.has_symbols(["ncclLsaBarrierSessionArrive_P"]),
    reason="_P shims absent: RCCL built without the [D] shim layer",
)
def test_unmarked_symbols_are_in_the_bitcode():
    """A bitcode with the shim layer defines every row not marked ``requires_fix``.

    Most rows are ``_P``/``_X`` shims that came with that layer, so an older
    bitcode lacks them and the test skips there.  Binding a missing symbol
    raises, so this catches a misspelt or unexported row before a kernel
    does.
    """
    from nccl.core.device.flydsl._ops import BASE_SYMBOLS

    available = _bitcode.exported_symbols()
    missing = sorted(s for s in BASE_SYMBOLS if s not in available)
    assert not missing, f"bound without requires_fix but not in the bitcode: {missing}"


def test_fp8_entry_points_are_absent():
    """RCCL's device ReduceSum/Copy has no fp8 -- F8E4M3/F8E5M2 are CUDA-only.

    Asserted so a future binding fails loudly rather than silently
    mis-binding a symbol that does not exist on AMD.
    """
    from nccl.core.device.flydsl import SYMBOLS

    assert not [s for s in SYMBOLS if "F8E" in s]
