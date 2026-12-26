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
    },
    "coop_init_warp": {
        "symbol": "ncclCoopAnyInitWarp",
        "args": ["uint64"],
        "ret": "void",
    },
    "coop_init_lanes": {
        "symbol": "ncclCoopAnyInitLanes",
        "args": ["uint64",    # ncclCoopAny* coop
                 "uint64"],   # ncclCoopMask_t lane_mask (i64 in the IR)
        "ret": "void",
        # Wave64 limit: thread_rank() counts only the mask's low 32 bits,
        # because nccl_lanemask_lt() (hip_compat.h) is 32-bit and gives
        # lanes 32-63 0xFFFFFFFF. A mask with lanes 32-63 gives them wrong
        # ranks -- all of them rank 32 under a full mask, every lane rank 0
        # under an upper-half mask -- so the GIN puts, barriers and flush
        # that split work by thread_rank() skip or repeat it. On wave64 keep
        # the mask within lanes 0-31; wave32 targets are unaffected.
    },
    "coop_init_warp_span": {
        "symbol": "ncclCoopAnyInitWarpSpan",
        "args": ["uint64",    # ncclCoopAny* coop
                 "int32",     # warp0
                 "int32",     # nWarps
                 "int32",     # id
                 "uint64"],   # void* barrierLds
        "ret": "void",
        # barrierLds may be 0 for data-only use (size/rank/num_threads).
        # It must be real LDS for coop_sync -- see ops.coop_sync.
    },
    "coop_init_cta": {
        "symbol": "ncclCoopAnyInitCta",
        "args": ["uint64"],
        "ret": "void",
    },

    "coop_thread_rank": {
        "symbol": "ncclCoopThreadRank",
        "args": ["uint64"],
        "ret": "int32",
    },
    "coop_size": {
        "symbol": "ncclCoopSize",
        "args": ["uint64"],
        "ret": "int32",
    },
    "coop_num_threads": {
        "symbol": "ncclCoopNumThreads",
        "args": ["uint64"],
        "ret": "int32",
    },
    "coop_sync": {
        "symbol": "ncclCoopSync",
        "args": ["uint64"],
        "ret": "void",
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
        "args": ["uint64"], "ret": "int32",
        "requires_fix": True,
    },
    "devcomm_nranks": {
        "symbol": "ncclDevComm_NRanks",
        "args": ["uint64"], "ret": "int32",
        "requires_fix": True,
    },
    "devcomm_lsa_rank": {
        "symbol": "ncclDevComm_LsaRank",
        "args": ["uint64"], "ret": "int32",
        "requires_fix": True,
    },
    "devcomm_lsa_size": {
        "symbol": "ncclDevComm_LsaSize",
        "args": ["uint64"], "ret": "int32",
        "requires_fix": True,
    },
    "devcomm_sizeof": {
        "symbol": "ncclDevComm_sizeof",
        "args": [], "ret": "uint64",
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
    # Session init is bound as barrier_lsa_init_h (InitH_P, handle by
    # pointer).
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
        "symbol": "ncclLsaBarrierSession_C_size",
        "args": (),
        "ret": "uint64",
    },
    # Align session storage to this, as for gin_alignof: the Init shims
    # placement-new the session there, and it holds 8-byte members.
    "barrier_session_alignof": {
        "symbol": "ncclLsaBarrierSession_C_alignof",
        "args": (),
        "ret": "uint64",
    },
    # ncclLsaBarrierSessionDestroy runs ~ncclLsaBarrierSession (lsa_barrier__funcs.h:43-54): thread_rank()==0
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
    # ncclDevComm_LsaBarrier() is not exported and returns ncclLsaBarrierHandle
    # by value, which a scalar FFI cannot receive. Instead the caller allocates handle_sizeof() bytes of device scratch, fills it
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
    },


    "resource_buffer_local_pointer": {
        "symbol": "ncclGetResourceBufferLocalPointer_X",
        "args": ["uint64",    # ncclDevComm const* comm
                 "uint32"],   # ncclDevResourceHandle
        "ret": "uint64",
    },
    "resource_buffer_lsa_pointer": {
        "symbol": "ncclGetResourceBufferLsaPointer_X",
        "args": ["uint64",    # comm
                 "uint32",    # handle
                 "int32"],    # peer
        "ret": "uint64",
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
    },


    "gin_sizeof": {
        "symbol": "ncclGin_C_sizeof",
        "args": [],
        "ret": "uint64",
    },
    # Align ncclGin_C storage to this: under-aligned storage faults on the
    # 8-byte load of its ncclDevComm reference.
    "gin_alignof": {
        "symbol": "ncclGin_C_alignof",
        "args": [],
        "ret": "uint64",
    },
    "gin_init": {
        "symbol": "ncclGin_C_init_P",
        "args": ["uint64",    # ncclGin_C* net (caller-allocated)
                 "uint32",    # backendMask
                 "uint64",    # ncclDevComm const* comm
                 "int32"],    # contextIndex
        "ret": "void",
    },
    "gin_read_signal": {
        "symbol": "ncclGinReadSignal_P",
        "args": ["uint64", "uint32", "int32", "int32"],   # net, signal, bits, ord
        "ret": "uint64",
    },
    "gin_read_counter": {
        "symbol": "ncclGinReadCounter_P",
        "args": ["uint64", "uint32", "int32", "int32"],   # net, counter, bits, ord
        "ret": "uint64",
    },
    "gin_reset_signal": {
        "symbol": "ncclGinResetSignal_P",
        "args": ["uint64", "uint32"],
        "ret": "void",
    },
    "gin_reset_counter": {
        "symbol": "ncclGinResetCounter_P",
        "args": ["uint64", "uint32"],
        "ret": "void",
    },
    "gin_flush": {
        "symbol": "ncclGinFlush_P",
        "args": ["uint64", "uint64", "int32"],            # net, coop*, ord
        "ret": "void",
    },
    "gin_wait_signal": {
        "symbol": "ncclGinWaitSignal_P",
        "args": ["uint64", "uint64", "uint32", "uint64", "int32", "int32"],
        "ret": "void",
    },
    "gin_wait_counter": {
        "symbol": "ncclGinWaitCounter_P",
        "args": ["uint64", "uint64", "uint32", "uint64", "int32", "int32"],
        "ret": "void",
    },
    "gin_signal_shadow_ptr": {
        "symbol": "ncclGinGetSignalShadowPtr_P",
        "args": ["uint64", "uint32"],
        "ret": "uint64",
    },


    "gin_backend_mask_all": {
        "symbol": "ncclGin_BackendMaskAll",
        "args": [],
        "ret": "uint32",
    },


    "gin_connection_id": {
        "symbol": "ncclGin_C_connectionId_P",
        "args": ["uint64"],
        "ret": "uint32",
    },
    "gin_context_id": {
        "symbol": "ncclGin_C_contextId_P",
        "args": ["uint64"],
        "ret": "uint32",
    },
    "gin_handle": {
        "symbol": "ncclGin_C_ginHandle_P",
        "args": ["uint64"],
        "ret": "uint64",
    },
    "gin_shadows": {
        "symbol": "ncclGin_C_signalShadows_P",
        "args": ["uint64"],
        "ret": "uint64",
    },


    # -- GIN layer 2: data movement ---------------------------------------
    # All take ncclTeam AND ncclCoopAny by value upstream; the _P shims take
    # a coop pointer and flatten the team into {nRanks, rank, stride}.
    #
    # Signal op: 0=inc, 1=add; any other value is inc.
    # given/required release scope: 0=thread, 1=block, 2=device, 3=system.
    # This is HIP's numbering, not libcu++'s (where system is 0, as in the
    # cute binding). An unknown given scope is thread and an unknown required
    # scope is system, so either way the call fences.
    # gin_put_value's size is 1, 2, 4 or 8; any other size sends nothing.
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
    },

    # -- GIN armed puts (experimental, Anvil SDMA, gfx1250) ----------------
    #
    # define i64 @ncclGinArmedPost_P(ptr %0, ptr %1, ptr %2, i64 %3, ptr %4,
    #                                i64 %5, i64 %6, i32 %7)
    # define i64 @ncclGinArmedSend_P(ptr %0)
    # define range(i32 0, 2) i32 @ncclGinArmedDone_P(ptr %0, i64 %1)
    # define i32 @ncclGinArmedSendMany_P(ptr %0, i32 %1, ptr %2)
    # define ptr @ncclGinArmedGroupChannel_P(ptr %0, i32 %1)
    # define i64 @ncclGinArmedGroupSend_P(ptr %0)
    #
    # The channel is the device address ArmedChannel (``_armed``) gets from
    # ncclGinAnvilArmedChannelCreate.  Post takes no coop and no team: one
    # thread posts, and the channel already names the peer.  Post and Send
    # return the put's sequence number, 0 when nothing was posted or sent
    # (off gfx1250, a full channel, bad arguments); Done returns 1 once put
    # `seq` has completed.  See gin_anvil_sdma_armed.h for the rules.
    #
    # SendMany sends the next posted put on each of n channels whose
    # addresses the caller wrote to a device array (one fence for all of
    # them, much cheaper than a send on each); seqs is 0 or a device array
    # that gets each sequence number sent.  A group (ArmedGroup) is a set of
    # channels sharing one trigger: post on its members (group_channel) as
    # on any channel, then group_send sends the next round, one put on every
    # member, with a single store, and returns the round, or 0 until every
    # member has posted it.
    "gin_armed_post": {
        "symbol": "ncclGinArmedPost_P",
        "args": ["uint64",                       # ncclGin_C* net
                 "uint64",                       # channel
                 "uint64", "uint64",             # dstWin, dstOffset
                 "uint64", "uint64",             # srcWin, srcOffset
                 "uint64",                       # bytes
                 "uint32"],                      # signal (SignalInc on the peer)
        "ret": "uint64",                         # sequence number, or 0
    },
    "gin_armed_send": {
        "symbol": "ncclGinArmedSend_P",
        "args": ["uint64"],                      # channel
        "ret": "uint64",                         # sequence number sent, or 0
    },
    "gin_armed_done": {
        "symbol": "ncclGinArmedDone_P",
        "args": ["uint64", "uint64"],            # channel, seq
        "ret": "int32",                          # 1 once put seq has completed
    },
    "gin_armed_send_many": {
        "symbol": "ncclGinArmedSendMany_P",
        "args": ["uint64",                       # device array of n channels
                 "int32",                        # n
                 "uint64"],                      # seqs: device array of n uint64, or 0
        "ret": "int32",                          # puts sent
    },
    "gin_armed_group_channel": {
        "symbol": "ncclGinArmedGroupChannel_P",
        "args": ["uint64", "int32"],             # group, member i (goes to peers[i])
        "ret": "uint64",                         # the member's channel, or 0
    },
    "gin_armed_group_send": {
        "symbol": "ncclGinArmedGroupSend_P",
        "args": ["uint64"],                      # group
        "ret": "uint64",                         # round sent, or 0
    },
    "world_nranks": {
        "symbol": "ncclDevComm_WorldTeam_NRanks_P",
        "args": ["uint64"],
        "ret": "int32",
    },
    "world_rank": {
        "symbol": "ncclDevComm_WorldTeam_Rank_P",
        "args": ["uint64"],
        "ret": "int32",
    },
    "world_stride": {
        "symbol": "ncclDevComm_WorldTeam_Stride_P",
        "args": ["uint64"],
        "ret": "int32",
    },


    "gin_init_rsm": {
        "symbol": "ncclGin_C_initRSM_P",
        "args": ["uint64", "uint32", "uint64", "int32", "int32"],
        "ret": "void",
    },


    # -- GIN + composite barrier sessions ---------------------------------
    # Stock entry points take coop/gin/team/handles BY VALUE; the _P shims
    # take pointers and flatten. Sessions are NOT copyable (barrier.h:31):
    # each thread needs its own storage.
    "gin_barrier_session_sizeof": {
        "symbol": "ncclGinBarrierSession_C_size",
        "args": [], "ret": "uint64",
    },
    "barrier_session_c_sizeof": {
        "symbol": "ncclBarrierSession_C_size",
        "args": [], "ret": "uint64",
    },
    "gin_barrier_session_alignof": {
        "symbol": "ncclGinBarrierSession_C_alignof",
        "args": [], "ret": "uint64",
    },
    "barrier_session_c_alignof": {
        "symbol": "ncclBarrierSession_C_alignof",
        "args": [], "ret": "uint64",
    },
    "gin_barrier_init": {
        "symbol": "ncclGinBarrierSessionInit_P",
        "args": ["uint64",                      # session
                 "uint64",                      # coop
                 "uint64",                      # ncclGin_C*
                 "int32", "int32", "int32",     # team nRanks, rank, stride
                 "uint32", "uint32",            # handle signal0, unused
                 "uint32"],                     # index
        "ret": "void",
    },
    "gin_barrier_sync": {
        "symbol": "ncclGinBarrierSessionSync_P",
        "args": ["uint64", "uint64", "int32", "uint32"],
        "ret": "void",
    },
    # Explicit teams and handles. This builds no dense GIN barrier, so a sync
    # with the Put fence synchronizes the GIN peers only when the devcomm's
    # ginContextStride equals the rail stride (lsaSize). Otherwise, with more
    # than one GPU per node, a FULL connection's sync runs no barrier and a
    # CUSTOM_STRIDE below lsaSize runs only the LSA barrier. For the world
    # barrier use hybrid_barrier_init_world.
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
        "ret": "void",
    },
    # The world hybrid barrier (ncclTeamTagWorld): LSA, rail and dense GIN
    # teams and the hybrid barrier handles come from the devcomm, which needs
    # barrierCount > index.
    "hybrid_barrier_init_world": {
        "symbol": "ncclBarrierSessionInitWorld_P",
        "args": ["uint64",                      # session
                 "uint64",                      # coop
                 "uint64",                      # ncclGin_C*
                 "uint32"],                     # index
        "ret": "void",
    },
    "hybrid_barrier_sync": {
        "symbol": "ncclBarrierSessionSync_P",
        "args": ["uint64", "uint64", "int32", "uint32"],
        "ret": "void",
    },
    # Runs ~ncclBarrierSession, whose inner LSA session writes its epoch back
    # for the next session on this handle and index. Call it from every
    # thread of the coop after the last sync.
    "hybrid_barrier_destroy": {
        "symbol": "ncclBarrierSessionDestroy",
        "args": ["uint64"],                     # session
        "ret": "void",
    },
    "devcomm_world_gin_barrier": {
        "symbol": "ncclDevComm_WorldGinBarrier_P",
        "args": ["uint64", "uint64", "uint64"],
        "ret": "void",
    },
    "devcomm_rail_gin_barrier": {
        "symbol": "ncclDevComm_RailGinBarrier_P",
        "args": ["uint64", "uint64", "uint64"],
        "ret": "void",
    },
    "devcomm_hybrid_rail_gin_barrier": {
        "symbol": "ncclDevComm_HybridRailGinBarrier_P",
        "args": ["uint64", "uint64", "uint64"],
        "ret": "void",
    },
    "devcomm_hybrid_lsa_barrier": {
        "symbol": "ncclDevComm_HybridLsaBarrier_P",
        "args": ["uint64", "uint64"],
        "ret": "void",
    },

}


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
#     Take ncclCoopAny by value; see _bitcode.slim_bitcode for why that is
#     unbindable.  The barrier sessions are bound through the _P shims
#     above; the others would need shims in bindings/ir that take
#     `ncclCoopAny*` instead.  Several take
#     `ptr addrspace(5) byref(%struct.ncclTeam) align 4`, where the
#     alignment is load-bearing: getting it wrong corrupts rather than
#     failing to link (cf. NCCL issue #2242 / PR #2243).
#
# ncclGetMultimemPointer, ncclGetLsaMultimemPointer
#     No AMD target has multimem, so these would return an unmapped
#     multicast address.
