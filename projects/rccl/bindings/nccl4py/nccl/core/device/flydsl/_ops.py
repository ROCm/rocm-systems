# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""ABI metadata for the RCCL device-API symbols this package binds.

One table, no hand-written wrappers -- ``ops.py`` generates every wrapper
from these entries.  Adding a symbol means adding a row.

**Every signature here was read from the built bitcode, not from the C
header.**  The two disagree in ways that decide whether a symbol is bindable
at all: ``ncclTeam`` is declared by value in the header but the compiler
flattens it to three ``i32`` at the call boundary, while ``ncclCoopAny`` is
also declared by value and really is passed as a struct -- which no scalar
FFI can express.  Re-read the bitcode after any RCCL bump rather than
trusting this file::

    llvm-dis librccl_device.bc -o - | grep '^define.*@ncclCoop'

FlyDSL's ``_TYPE_MAP`` carries only int32/uint32/int64/uint64/float32/
float64 and ``void``.  Pointers therefore cross as ``uint64`` and are
rebuilt device-side with ``fx.inttoptr``, which restores the address space
explicitly at the use site.
"""

from __future__ import annotations

__all__ = ["RCCL_DEVICE_FUNCTIONS", "SYMBOLS", "COOP_ANY_BYTES"]

#: ``sizeof(ncclCoopAny)``: a 16-byte ``Storage`` plus an 8-byte vtable
#: pointer (``coop.h``).  Callers allocate this much device scratch per coop
#: handle; the layout is never mirrored in Python, only the size is used.
COOP_ANY_BYTES = 24


RCCL_DEVICE_FUNCTIONS: dict[str, dict] = {

    # -- [A] no live ncclDevComm required ---------------------------------
    #
    # define ptr @ncclGetPeerPointerTeam(ptr %0, i64 %1,
    #                                    i32 %2, i32 %3, i32 %4, i32 %5)
    #
    # ncclTeam is {nRanks, rank, stride} and arrives already flattened --
    # no byval, no struct type -- so this binds directly.  The positional
    # mapping is confirmed from the function body, not from the struct
    # declaration order: the body computes
    #     i = lsaRank + (%5 - %3) * %4
    # which is `lsaRank + (peer - tm.rank) * tm.stride`, so %3 is rank and
    # %4 is stride.  %2 (nRanks) is unused by the arithmetic but is part of
    # the ABI and must still be passed.
    "get_peer_pointer_team": {
        "symbol": "ncclGetPeerPointerTeam",
        "args": ["uint64",   # ncclWindow_t window
                 "uint64",   # size_t offset
                 "int32",    # team.nRanks
                 "int32",    # team.rank
                 "int32",    # team.stride
                 "int32"],   # peer
        "ret": "uint64",     # void*
        "pure": True,
        "section": "A",
    },

    # -- [B] coop groups ---------------------------------------------------
    #
    # The init functions take `ncclCoopAny*` -- a plain pointer, bindable.
    # It is the *by-value* `ncclCoopAny` parameter on the barrier and
    # ReduceCopy families that is unbindable, not the type itself.
    #
    # Each init writes a vtable pointer into the caller's buffer; the
    # accessors then dispatch through it.  Querying a buffer that was never
    # initialized chases a null vtable and faults with
    # hipErrorIllegalAddress -- that is a caller bug, so always init first.
    "coop_init_thread": {
        "symbol": "ncclCoopAnyInitThread",
        "args": ["uint64"],
        "ret": "void",
        "pure": False,
        "section": "B",
    },
    "coop_init_warp": {
        "symbol": "ncclCoopAnyInitWarp",
        "args": ["uint64"],
        "ret": "void",
        "pure": False,
        "section": "B",
    },
    "coop_init_lanes": {
        "symbol": "ncclCoopAnyInitLanes",
        "args": ["uint64",    # ncclCoopAny* coop
                 "uint64"],   # ncclCoopMask_t lane_mask (i64 in the IR)
        "ret": "void",
        "pure": False,
        "section": "B",
    },
    "coop_init_warp_span": {
        "symbol": "ncclCoopAnyInitWarpSpan",
        "args": ["uint64",    # ncclCoopAny* coop
                 "int32",     # warp0
                 "int32",     # nWarps
                 "int32",     # id
                 "uint64"],   # void* barrierLds
        "ret": "void",
        "pure": False,
        "section": "B",
        # barrierLds may be 0 for data-only use (size/rank/num_threads).
        # It must be real LDS for coop_sync -- see ops.coop_sync.
    },
    "coop_init_cta": {
        "symbol": "ncclCoopAnyInitCta",
        "args": ["uint64"],
        "ret": "void",
        "pure": False,
        "section": "B",
    },

    # Accessors. Not `pure`: they load through the vtable pointer, so they
    # depend on memory the init wrote. Marking them pure would license the
    # compiler to hoist them above their own initialization.
    "coop_thread_rank": {
        "symbol": "ncclCoopThreadRank",
        "args": ["uint64"],
        "ret": "int32",
        "pure": False,
        "section": "B",
    },
    "coop_size": {
        "symbol": "ncclCoopSize",
        "args": ["uint64"],
        "ret": "int32",
        "pure": False,
        "section": "B",
    },
    "coop_num_threads": {
        "symbol": "ncclCoopNumThreads",
        "args": ["uint64"],
        "ret": "int32",
        "pure": False,
        "section": "B",
    },
    "coop_sync": {
        "symbol": "ncclCoopSync",
        "args": ["uint64"],
        "ret": "void",
        "pure": False,
        "section": "B",
    },

    # -- [A'] ncclDevComm field accessors ---------------------------------
    #
    # These require the bindings/ir fix that marks them NCCL_IR_EXPORT
    # rather than bare NCCL_IR_EXTERN_C. Against an unfixed RCCL they are
    # absent from the bitcode entirely (globaldce strips them), so anything
    # using them must be gated on `has_symbols()`.
    #
    # ncclDevComm is a public C struct and the header calls these
    # deprecated; they exist for code generators that cannot express the
    # struct layout, which is exactly our case. Offsets are NOT 0/4/8/12:
    # `magic` and `version` lead, and `nRanks_rcp32` sits between nRanks
    # and lsaRank -- the accessors read +8/+12/+20/+24.
    "devcomm_rank": {
        "symbol": "ncclDevComm_Rank",
        "args": ["uint64"], "ret": "int32", "pure": True, "section": "A",
        "requires_fix": True,
    },
    "devcomm_nranks": {
        "symbol": "ncclDevComm_NRanks",
        "args": ["uint64"], "ret": "int32", "pure": True, "section": "A",
        "requires_fix": True,
    },
    "devcomm_lsa_rank": {
        "symbol": "ncclDevComm_LsaRank",
        "args": ["uint64"], "ret": "int32", "pure": True, "section": "A",
        "requires_fix": True,
    },
    "devcomm_lsa_size": {
        "symbol": "ncclDevComm_LsaSize",
        "args": ["uint64"], "ret": "int32", "pure": True, "section": "A",
        "requires_fix": True,
    },

    # -- [D] flat scalar-ABI shims ----------------------------------------
    #
    # The by-value originals cannot be bound here at all and crash AMDGPU
    # codegen if linked; see the "deliberately NOT bound" note below. The
    # _P variants take ncclCoopAny by pointer and flatten ncclTeam, and
    # exist only with the bindings/ir shim layer.
    #
    # ncclLocalReduceSumCopy needs no window, team or communicator, so it
    # is the one ReduceCopy family that is correctness-testable on a
    # single GPU.
    "local_reduce_sum_copy_f32": {
        "symbol": "ncclLocalReduceSumCopy_F32_P",
        "args": ["uint64",   # ncclCoopAny const* coop
                 "int32",    # nSrc
                 "uint64",   # float* srcBase
                 "uint64",   # size_t srcDispl
                 "int32",    # nDst
                 "uint64",   # float* dstBase
                 "uint64",   # size_t dstDispl
                 "uint64"],  # size_t count
        "ret": "void",
        "pure": False,
        "section": "D",
        "requires_fix": True,
    },
    # -- [C] barrier family, via the local pointer-taking _P shims ---------
    #
    # Stock entry points take ncclCoopAny BY VALUE ([16 x i8] aggregate):
    #   define void @ncclLsaBarrierSessionArrive(
    #       ptr, %"struct.ncclCoopAny::Storage", ptr, i32)
    # The _P shims dereference-and-forward instead:
    #   define void @ncclLsaBarrierSessionArrive_P(ptr, ptr, i32)
    # Mirrors upstream NVIDIA/nccl 4682d4f2 (ncclIrCoop const*).
    #
    # `order` is an int, not an enum: cuda::memory_order has no fixed FFI
    # spelling. 2=acquire, 3=release, matching libcu++.
    #
    # Session init is bound only as barrier_lsa_init_h (InitH_P, handle by
    # pointer); see "Deliberately NOT bound" for ncclLsaBarrierSessionInit_P.
    "barrier_arrive": {
        "symbol": "ncclLsaBarrierSessionArrive_P",
        "args": ("uint64", "uint64", "int32"),
        "ret": "void",
    },
    "barrier_wait": {
        "symbol": "ncclLsaBarrierSessionWait_P",
        "args": ("uint64", "uint64", "int32"),
        "ret": "void",
    },
    "barrier_sync": {
        "symbol": "ncclLsaBarrierSessionSync_P",
        "args": ("uint64", "uint64", "int32"),
        "ret": "void",
    },
    "barrier_session_sizeof": {
        "symbol": "ncclLsaBarrierSession_C_sizeof",
        "args": (),
        "ret": "uint64",
    },
    # [rebase-14c0221] Upstream ncclLsaBarrierSessionDestroy, promoted to
    # NCCL_IR_EXPORT by jobs/matched-14c0221/patch-barrier-destroy.sh. Runs
    # ~ncclLsaBarrierSession (lsa_barrier__funcs.h:43-54): thread_rank()==0
    # of the session's coop stores the epoch to
    # state[nBarriers + index] of the barrier resource buffer, then
    # coop.sync(). Call it from EVERY thread of the coop (it syncs), after
    # the last arrive/wait, exactly where the C++ destructor would run.
    "barrier_session_destroy": {
        "symbol": "ncclLsaBarrierSessionDestroy",
        "args": ("uint64",),     # ncclLsaBarrierSession_C* session
        "ret": "void",
        "requires_fix": True,
    },

    # -- [C] barrier handle, via the out-pointer accessors -----------------
    #
    # ncclDevComm_LsaBarrier() is declared in nccl_device_wrapper.h, never
    # defined, and returns ncclLsaBarrierHandle BY VALUE -- unreachable from
    # a scalar FFI on both counts. patch-barrier-handle.sh adds:
    #   define void @ncclDevComm_LsaBarrier_P(ptr comm, ptr out)
    #   define i64  @ncclLsaBarrierHandle_sizeof()
    #   define void @ncclLsaBarrierSessionInitH_P(ptr, ptr, ptr,
    #                                             i32, i32, i32, ptr, i32)
    # The caller allocates handle_sizeof() bytes of device scratch, fills it
    # with LsaBarrier_P, and passes the address to InitH_P. The struct layout
    # is never mirrored in Python -- only its size is used.
    "devcomm_lsa_barrier": {
        "symbol": "ncclDevComm_LsaBarrier_P",
        "args": ("uint64", "uint64"),
        "ret": "void",
    },
    "barrier_handle_sizeof": {
        "symbol": "ncclLsaBarrierHandle_sizeof",
        "args": (),
        "ret": "uint64",
    },
    "barrier_lsa_init_h": {
        "symbol": "ncclLsaBarrierSessionInitH_P",
        "args": ("uint64", "uint64", "uint64", "int32", "int32", "int32",
                 "uint64", "uint32"),
        "ret": "void",
    },


    "devcomm_lsa_multimem": {
        "symbol": "ncclDevComm_LsaMultimem_P",
        "args": ["uint64",    # ncclDevComm const* comm
                 "uint64"],   # unsigned long long* out mcBasePtr
        "ret": "void",
        "pure": False,
        "section": "D",
    },
    "multimem_pointer": {
        "symbol": "ncclGetMultimemPointer_P",
        "args": ["uint64",    # ncclWindow_t w
                 "uint64",    # size_t offset
                 "uint64"],   # mcBasePtr (the flattened handle)
        "ret": "uint64",      # void*
        "pure": True,
        "section": "D",
    },
    "lsa_multimem_pointer": {
        "symbol": "ncclGetLsaMultimemPointer_X",
        "args": ["uint64",    # ncclWindow_t w
                 "uint64",    # size_t offset
                 "uint64"],   # ncclDevComm const* comm
        "ret": "uint64",      # void*
        "pure": True,
        "section": "D",
    },


    "resource_buffer_local_pointer": {
        "symbol": "ncclGetResourceBufferLocalPointer_X",
        "args": ["uint64",    # ncclDevComm const* comm
                 "uint32"],   # ncclDevResourceHandle
        "ret": "uint64",
        "pure": True,
        "section": "E",
    },
    "resource_buffer_lsa_pointer": {
        "symbol": "ncclGetResourceBufferLsaPointer_X",
        "args": ["uint64",    # comm
                 "uint32",    # handle
                 "int32"],    # peer
        "ret": "uint64",
        "pure": True,
        "section": "E",
    },
    "resource_buffer_peer_pointer": {
        "symbol": "ncclGetResourceBufferPeerPointer_X",
        "args": ["uint64",    # comm
                 "uint32",    # handle
                 "int32",     # team.nRanks  (FIRST -- core.h:47)
                 "int32",     # team.rank
                 "int32",     # team.stride
                 "int32"],    # peer
        "ret": "uint64",
        "pure": True,
        "section": "E",
    },
    "resource_buffer_multimem_pointer": {
        "symbol": "ncclGetResourceBufferMultimemPointer_X",
        "args": ["uint64",    # comm
                 "uint32",    # handle
                 "uint64"],   # mcBasePtr (flattened ncclMultimemHandle)
        "ret": "uint64",
        "pure": True,
        "section": "E",
    },
    "resource_buffer_lsa_multimem_pointer": {
        "symbol": "ncclGetResourceBufferLsaMultimemPointer_X",
        "args": ["uint64",    # comm
                 "uint32"],   # handle
        "ret": "uint64",
        "pure": True,
        "section": "E",
    },


    "gin_sizeof": {
        "symbol": "ncclGin_C_sizeof",
        "args": [],
        "ret": "uint64",
        "pure": True,
        "section": "F",
    },
    "gin_init": {
        "symbol": "ncclGin_C_init_P",
        "args": ["uint64",    # ncclGin_C* net (caller-allocated)
                 "uint32",    # backendMask
                 "uint64",    # ncclDevComm const* comm
                 "int32"],    # contextIndex
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_read_signal": {
        "symbol": "ncclGinReadSignal_P",
        "args": ["uint64", "uint32", "int32", "int32"],   # net, signal, bits, ord
        "ret": "uint64",
        "pure": False,
        "section": "F",
    },
    "gin_read_counter": {
        "symbol": "ncclGinReadCounter_P",
        "args": ["uint64", "uint32", "int32", "int32"],   # net, counter, bits, ord
        "ret": "uint64",
        "pure": False,
        "section": "F",
    },
    "gin_reset_signal": {
        "symbol": "ncclGinResetSignal_P",
        "args": ["uint64", "uint32"],
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_reset_counter": {
        "symbol": "ncclGinResetCounter_P",
        "args": ["uint64", "uint32"],
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_flush": {
        "symbol": "ncclGinFlush_P",
        "args": ["uint64", "uint64", "int32"],            # net, coop*, ord
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_wait_signal": {
        "symbol": "ncclGinWaitSignal_P",
        "args": ["uint64", "uint64", "uint32", "uint64", "int32", "int32"],
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_wait_counter": {
        "symbol": "ncclGinWaitCounter_P",
        "args": ["uint64", "uint64", "uint32", "uint64", "int32", "int32"],
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_signal_shadow_ptr": {
        "symbol": "ncclGinGetSignalShadowPtr_P",
        "args": ["uint64", "uint32"],
        "ret": "uint64",
        "pure": True,
        "section": "F",
    },


    "gin_backend_mask_all": {
        "symbol": "ncclGin_BackendMaskAll",
        "args": [],
        "ret": "uint32",
        "pure": True,
        "section": "F",
    },


    "gin_connection_id": {
        "symbol": "ncclGin_C_connectionId_P",
        "args": ["uint64"],
        "ret": "uint32",
        "pure": True,
        "section": "F",
    },
    "gin_context_id": {
        "symbol": "ncclGin_C_contextId_P",
        "args": ["uint64"],
        "ret": "uint32",
        "pure": True,
        "section": "F",
    },
    "gin_handle": {
        "symbol": "ncclGin_C_ginHandle_P",
        "args": ["uint64"],
        "ret": "uint64",
        "pure": True,
        "section": "F",
    },
    "gin_shadows": {
        "symbol": "ncclGin_C_signalShadows_P",
        "args": ["uint64"],
        "ret": "uint64",
        "pure": True,
        "section": "F",
    },


    # -- GIN layer 2: data movement ---------------------------------------
    # All take ncclTeam AND ncclCoopAny by value upstream; the _P shims take
    # a coop pointer and flatten the team into {nRanks, rank, stride}.
    "gin_put_value": {
        "symbol": "ncclGinPutValue_P",
        "args": ["uint64",                       # ncclGin_C* net
                 "int32", "int32", "int32",      # team nRanks, rank, stride
                 "int32",                        # peer
                 "uint64", "uint64",             # dstWin, dstOffset
                 "uint64", "uint64",             # value, size
                 "int32", "uint32", "int32", "uint64",   # signal quad
                 "uint64",                       # ncclCoopAny const* coop
                 "int32", "int32"],              # given/required release
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_put": {
        "symbol": "ncclGinPut_P",
        "args": ["uint64",
                 "int32", "int32", "int32",
                 "int32",
                 "uint64", "uint64",             # dstWin, dstOffset
                 "uint64", "uint64",             # srcWin, srcOffset
                 "uint64",                       # bytes
                 "int32", "uint32", "int32", "uint64",
                 "int32", "uint32",              # isCounter, counterId
                 "uint64",
                 "int32", "int32"],
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "gin_signal": {
        "symbol": "ncclGinSignal_P",
        "args": ["uint64",
                 "int32", "int32", "int32",
                 "int32",
                 "int32", "uint32", "int32", "uint64",
                 "uint64",
                 "int32", "int32"],
        "ret": "void",
        "pure": False,
        "section": "F",
    },
    "world_nranks": {
        "symbol": "ncclDevComm_WorldTeam_NRanks_P",
        "args": ["uint64"],
        "ret": "int32",
        "pure": True,
        "section": "F",
    },
    "world_rank": {
        "symbol": "ncclDevComm_WorldTeam_Rank_P",
        "args": ["uint64"],
        "ret": "int32",
        "pure": True,
        "section": "F",
    },
    "world_stride": {
        "symbol": "ncclDevComm_WorldTeam_Stride_P",
        "args": ["uint64"],
        "ret": "int32",
        "pure": True,
        "section": "F",
    },


    "gin_init_rsm": {
        "symbol": "ncclGin_C_initRSM_P",
        "args": ["uint64", "uint32", "uint64", "int32", "int32"],
        "ret": "void",
        "pure": False,
        "section": "F",
    },


    # -- GIN + composite barrier sessions ---------------------------------
    # Stock entry points take coop/gin/team/handles BY VALUE; the _P shims
    # take pointers and flatten. Sessions are NOT copyable (barrier.h:31):
    # each thread needs its own storage.
    "gin_barrier_session_sizeof": {
        "symbol": "ncclGinBarrierSession_C_sizeof",
        "args": [], "ret": "uint64", "pure": True, "section": "F",
    },
    "barrier_session_c_sizeof": {
        "symbol": "ncclBarrierSession_C_sizeof",
        "args": [], "ret": "uint64", "pure": True, "section": "F",
    },
    "gin_barrier_init": {
        "symbol": "ncclGinBarrierSessionInit_P",
        "args": ["uint64",                      # session
                 "uint64",                      # coop
                 "uint64",                      # ncclGin_C*
                 "int32", "int32", "int32",     # team nRanks, rank, stride
                 "uint32", "uint32",            # handle signal0, unused
                 "uint32"],                     # index
        "ret": "void", "pure": False, "section": "F",
    },
    "gin_barrier_sync": {
        "symbol": "ncclGinBarrierSessionSync_P",
        "args": ["uint64", "uint64", "int32", "uint32"],
        "ret": "void", "pure": False, "section": "F",
    },
    "hybrid_barrier_init": {
        "symbol": "ncclBarrierSessionInit_P",
        "args": ["uint64",                      # session
                 "uint64",                      # coop
                 "int32", "int32", "int32",     # inner team
                 "int32", "int32", "int32",     # outer team
                 "uint64",                      # ncclGin_C*
                 "uint64",                      # ncclLsaBarrierHandle*
                 "uint32", "uint32",            # outer signal0, unused
                 "uint32"],                     # index
        "ret": "void", "pure": False, "section": "F",
    },
    "hybrid_barrier_sync": {
        "symbol": "ncclBarrierSessionSync_P",
        "args": ["uint64", "uint64", "int32", "uint32"],
        "ret": "void", "pure": False, "section": "F",
    },
    "devcomm_world_gin_barrier": {
        "symbol": "ncclDevComm_WorldGinBarrier_P",
        "args": ["uint64", "uint64", "uint64"],
        "ret": "void", "pure": False, "section": "F",
    },
    "devcomm_rail_gin_barrier": {
        "symbol": "ncclDevComm_RailGinBarrier_P",
        "args": ["uint64", "uint64", "uint64"],
        "ret": "void", "pure": False, "section": "F",
    },
    "devcomm_hybrid_rail_gin_barrier": {
        "symbol": "ncclDevComm_HybridRailGinBarrier_P",
        "args": ["uint64", "uint64", "uint64"],
        "ret": "void", "pure": False, "section": "F",
    },
    "devcomm_hybrid_lsa_barrier": {
        "symbol": "ncclDevComm_HybridLsaBarrier_P",
        "args": ["uint64", "uint64"],
        "ret": "void", "pure": False, "section": "F",
    },

}


#: Symbols that exist only with the bindings/ir fixes applied. Used to skip
#: rather than fail when running against a stock RCCL build.
FIX_DEPENDENT_SYMBOLS: frozenset[str] = frozenset(
    spec["symbol"] for spec in RCCL_DEVICE_FUNCTIONS.values()
    if spec.get("requires_fix")
)

#: Symbols present in any RCCL build.
BASE_SYMBOLS: tuple[str, ...] = tuple(
    spec["symbol"] for spec in RCCL_DEVICE_FUNCTIONS.values()
    if not spec.get("requires_fix")
)


#: Mangled symbols to keep when slimming the bitcode.  Anything absent from
#: this list is dead-stripped, which is the point -- see ``_bitcode``.
SYMBOLS: tuple[str, ...] = tuple(
    spec["symbol"] for spec in RCCL_DEVICE_FUNCTIONS.values()
)


# ---------------------------------------------------------------------------
# Deliberately NOT bound, and why.
# ---------------------------------------------------------------------------
#
# ncclLsaBarrierSession{Init,Arrive,Wait,Sync}, ncclLsaReduceSum_*,
# ncclLsaCopy_*, ncclLsaReduceSumCopy_*, ncclMultimem*, ncclLocalReduceSumCopy_*
#     All take `%"struct.ncclCoopAny::Storage"` by value -- 72 of the 99
#     exported functions do.  A scalar FFI cannot express a struct
#     parameter, and AMDGPU codegen cannot lower one either.  These need
#     monomorphized extern "C" shims in bindings/ir/nccl_device_wrapper.h
#     that take `ncclCoopAny*` instead.  Several additionally take
#     `ptr addrspace(5) byref(%struct.ncclTeam) align 4`, where the
#     alignment is load-bearing: getting it wrong corrupts rather than
#     failing to link (cf. NCCL issue #2242 / PR #2243).
#
# ncclLsaBarrierSessionInit_P
#     Takes ncclLsaBarrierHandle BY VALUE, which the bitcode passes as a
#     `[2 x i32]` aggregate (arg 6) -- in the 2.30.7 and the 1a455a9 builds
#     alike. The table used to declare it uint64, a 1-vs-2-register ABI
#     mismatch. FlyDSL's FFI has no aggregate type, so it is not bound; use
#     barrier_lsa_init_h (ncclLsaBarrierSessionInitH_P, handle by pointer).
#
# ncclDevComm_Rank/_NRanks/_LsaRank/_LsaSize and the handle getters
#     Declared in the header but ABSENT from the built bitcode.  They are
#     marked `NCCL_IR_EXTERN_C __device__` rather than `NCCL_IR_EXPORT`, so
#     they lack `used, retain` and globaldce removes them during the
#     optimize step.  Zero `@ncclDevComm*` among the 99 defines.  A one-line
#     header change per symbol would fix it for every bitcode consumer.
#     The header itself calls them deprecated and slated for removal, so the
#     durable answer is reading ncclDevComm's public fields directly -- but
#     that needs a layout mirror, which this package otherwise avoids.
#
# ncclLsaBarrierSession_C_size, ncclGinBarrierSession_C_size,
# ncclBarrierSession_C_size
#     Same cause: NCCL_IR_EXTERN_C, hence stripped.  Intended precisely so
#     a Python device API could size session storage without duplicating
#     the C++ layout, which is exactly what this package would want.
#
# Section [C] (GIN, multi-node)
#     Out of scope here.  Needs a live ncclDevComm and the network
#     transport stack.
