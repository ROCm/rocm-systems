# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# The Python surface: a ctypes binding to the rccl_ep C ABI.
#
# See LICENSE.txt for license information

import ctypes
import os
import sys
from typing import Optional, Tuple, Union

import torch
import torch.distributed as dist

__version__ = "0.1.0"

# The public API uses int64 topk indices.
__all__ = ["ElasticBuffer", "EventOverlap", "EPHandle", "topk_idx_t"]

topk_idx_t = torch.int64

# The fp8 payload dtypes dispatch accepts: 1-byte e4m3, in whichever variant the caller's GPU uses.
_FP8_DTYPES = tuple(getattr(torch, n) for n in ("float8_e4m3fn", "float8_e4m3fnuz")
                    if hasattr(torch, n))
_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        # An EP-capable librccl, loaded RTLD_GLOBAL before the extension so
        # that it and torch resolve to the same one. Without it the loader
        # binds our DT_NEEDED to whichever librccl arrived first, typically
        # torch's, which predates the device API this path needs.
        rccl = os.environ.get("RCCL_EP_LIBRCCL")
        if rccl and os.path.exists(rccl):
            ctypes.CDLL(rccl, mode=ctypes.RTLD_GLOBAL)

        default = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "librccl_ep.so"
        )
        # `or default`: an empty RCCL_EP_LIB would otherwise reach ctypes.CDLL(""),
        # which opens the main executable and fails with "undefined symbol: ep_create".
        path = os.environ.get("RCCL_EP_LIB") or default
        if path == default and not os.path.exists(default):
            # Built with ENABLE_RCCL_EP_IN_LIBRCCL: the entry points are in
            # librccl and no standalone library exists. Which layout you have
            # is a property of how RCCL was built, not anything visible here,
            # so the package handles both rather than making the caller say.
            # Named explicitly, because the bare dlopen failure would report a
            # missing librccl_ep.so to someone who deliberately did not build one.
            if not rccl:
                raise RuntimeError(
                    f"no {default}, and RCCL_EP_LIBRCCL is unset. Either install "
                    "the standalone library, or point RCCL_EP_LIBRCCL at an RCCL "
                    "built with ENABLE_RCCL_EP_IN_LIBRCCL -- see README.md."
                )
            path = rccl
        # RTLD_LOCAL for the extension itself: it exports the same symbol
        # names as librccl, and there is no reason to put those in the global
        # namespace. RTLD_DEEPBIND is not an option -- it would also redirect
        # the C++ runtime and HIP symbols shared with torch, and segfaults.
        lib = ctypes.CDLL(path, mode=ctypes.RTLD_LOCAL)
        P, I = ctypes.c_size_t, ctypes.c_int
        lib.ep_create.restype = ctypes.c_void_p
        # The unique id is an opaque binary blob, not a string: raw pointers
        # rather than c_char_p, which is for NUL-terminated data.
        lib.ep_create.argtypes = [I, I, ctypes.c_void_p, I, I, I]
        # ep_create with the ranks per node: ep_create is ep_create_nodes(..., num_ranks).
        lib.ep_create_nodes.restype = ctypes.c_void_p
        lib.ep_create_nodes.argtypes = [I, I, ctypes.c_void_p, I, I, I, I]
        lib.ep_configure.argtypes = [ctypes.c_void_p, I, I]
        lib.ep_window_bytes.restype = ctypes.c_size_t
        lib.ep_window_bytes.argtypes = [ctypes.c_void_p]
        lib.ep_destroy.restype = None
        lib.ep_destroy.argtypes = [ctypes.c_void_p]
        # Every data-path entry takes the caller's stream as a trailing argument.
        lib.ep_barrier.argtypes = [ctypes.c_void_p, P]
        lib.ep_plan.argtypes = [ctypes.c_void_p, P, I, P, P, P, P]
        lib.ep_dispatch.restype = I
        lib.ep_dispatch.argtypes = [ctypes.c_void_p, P, P, P, P, I, P, P, I, I, P, P, P, P, P, P]
        lib.ep_recv_counts.argtypes = [ctypes.c_void_p, P, P]
        lib.ep_expert_counts.argtypes = [ctypes.c_void_p, P, I, P, P]
        lib.ep_expand_build.restype = I
        lib.ep_expand_build.argtypes = [ctypes.c_void_p, P, I, I, P, P, P, P, P, P]
        lib.ep_expand_scatter.argtypes = [ctypes.c_void_p, I, P, P, P, P, I, P, P,
                                          I, I, P, I, I, P, P, I, P]
        lib.ep_combine.restype = I
        lib.ep_combine.argtypes = [ctypes.c_void_p, P, P, P, P, P, I, P, I, P, P, I, P, P, I, P]
        # Internode: the host int32 arrays are raw pointers, and ep_inter_bind,
        # which only records its arguments for the next call, takes no stream.
        lib.ep_inter_counts.argtypes = [ctypes.c_void_p, P, ctypes.c_void_p, P]
        lib.ep_inter_bind.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, P, I]
        lib.ep_get_unique_id.argtypes = [ctypes.c_void_p]
        lib.ep_unique_id_size.restype = I
        _LIB = lib
    return _LIB


def _ptr(t: Optional[torch.Tensor]) -> int:
    return 0 if t is None else t.data_ptr()


def _desc(t) -> str:
    """An argument as a ValueError describes it: dtype and shape for a tensor, else its type."""
    return f"{t.dtype} {tuple(t.shape)}" if isinstance(t, torch.Tensor) else type(t).__name__


def _on_current_device(t: torch.Tensor, name: str):
    dev = torch.device("cuda", torch.cuda.current_device())
    if t.device != dev:
        raise ValueError(f"{name} is on {t.device}, not the current device {dev}")


def _bias(t: Optional[torch.Tensor], name: str, num_tokens: int,
          hidden: int) -> Optional[torch.Tensor]:
    """Normalise a combine bias to what the kernel actually reads.

    combine.h loads bias0/bias1 as a dense bf16 [num_tokens, hidden] at 16-byte
    stride. A column slice of a wider buffer has the right shape and the wrong
    stride, and a float32 bias has the right stride and half the reach; neither
    raises anywhere, they just read from the wrong offsets. Copy the first and
    refuse the second, rather than converting silently -- a down-cast to bf16
    would change the result the strict-order accumulation exists to make exact.
    A bias of any other shape would be read past its end.
    """
    if t is None:
        return None
    if t.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16, got {t.dtype}")
    if tuple(t.shape) != (num_tokens, hidden):
        raise ValueError(f"{name} must be [{num_tokens}, {hidden}] (num_tokens, hidden), "
                         f"got {tuple(t.shape)}")
    _on_current_device(t, name)
    return t.contiguous()


def _align(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


class EventOverlap:
    """Completion handle returned by the data path.

    rccl_ep's data path runs synchronously on the current stream, so the event
    is already complete by the time it is handed back. The type is kept because
    callers hold it, pass it as `previous_event` and call `current_stream_wait`;
    all three stay meaningful, they just never block.
    """

    def __init__(self, event=None):
        self.event = event

    def current_stream_wait(self):
        if self.event is not None:
            torch.cuda.current_stream().wait_event(self.event)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class EPHandle:
    """Routing metadata produced by dispatch and consumed by combine.

    Attribute names are part of the public API, because callers read them
    directly.
    """

    def __init__(self):
        self.topk_idx = None                            # as passed, or a copy
        self.topk_idx_i32 = None
        # The dispatch's expert count, which a cached replay takes from here.
        self.num_experts = None
        self.slot = None                                # routing plan
        self.send_list = None                           # dense slot -> token
        self.sendc = None
        self.num_tokens = 0
        self.num_recv = 0
        self.recv_src_metadata = None                   # [n, 2 + num_topk]
        self.recv_topk_idx = None                       # local ids, [n, num_topk]
        self.dst_buffer_slot_idx = None
        self.psum_num_recv_tokens_per_scaleup_rank = None
        self.psum_num_recv_tokens_per_expert = None
        self.num_recv_tokens_per_expert_list = None
        self.expert_counts = None
        self.expert_offsets = None
        self.row_map = None                             # expanded layout only
        self.expert_alignment = 1
        self.expanded = False
        self.num_expanded_rows = 0
        # Internode only: this plan's [sendc] and [recvc] on the host, from the count
        # exchange; every dispatch or combine on the handle binds them (_inter_bind).
        self.inter_sendc = None
        self.inter_recvc = None


def _node_size(group, opt_in: bool) -> int:
    """The ranks per node of `group`, which is the whole group on one node. Collective over group.

    Nodes are grouped by NCCL_HOSTID, which is what RCCL itself groups ranks by, else the host
    name. A group that spans nodes needs every rank to opt in to the internode path (`opt_in`):
    NotImplementedError if no rank does, ValueError if only some do, and ValueError unless the
    nodes are equal in size, each holding contiguous ranks. The opt-in is gathered with the
    host, so every rank reaches the same verdict and none goes on alone into the collectives
    that follow."""
    world = dist.get_world_size(group)
    if world == 1:
        return 1
    import socket
    gathered = [None] * world
    dist.all_gather_object(gathered, (os.environ.get("NCCL_HOSTID") or socket.gethostname(),
                                      bool(opt_in)), group)
    hosts = [host for host, _ in gathered]
    nodes = len(set(hosts))
    if nodes == 1:
        return world
    opted = [r for r, (_, o) in enumerate(gathered) if o]
    if not opted:
        raise NotImplementedError(f"this group spans {nodes} nodes, and the internode path is opt-in: "
                                  f"pass allow_internode=True on every rank")
    if len(opted) != world:
        raise ValueError(f"this group spans {nodes} nodes, and allow_internode=True must be given on every "
                         f"rank; only ranks {opted} gave it")
    node_size = hosts.count(hosts[0])
    if (world % node_size != 0 or nodes != world // node_size
            or any(hosts[r] != hosts[r - r % node_size] for r in range(world))):
        raise ValueError(f"the internode path needs equal nodes, each holding contiguous "
                         f"ranks; this communicator's nodes are {hosts}")
    return node_size


class ElasticBuffer:
    """Expert-parallel dispatch/combine buffer.

    Implemented: BF16 and FP8 dispatch, expanded (grouped-by-expert) dispatch
    with alignment and zero padding, cached replay, both combine reduction
    recipes, one or two bias tensors, and deterministic ordering -- which is
    inherent here, since routing uses no atomics and no arrival-order
    dependence, so repeated runs are byte-identical.

    Within a node every peer is reached by load and store. A group that spans
    several nodes takes the internode path, which reaches peers on other nodes
    by RCCL send/recv, as one flat (1, num_ranks) domain. That path is opt-in:
    every rank passes allow_internode=True. A group that spans nodes raises, at
    construction, NotImplementedError when no rank opts in and ValueError when
    only some ranks do. Nodes are grouped by NCCL_HOSTID, else the host name; they
    must be equal in size, each holding contiguous ranks. allow_hybrid_mode is
    accepted and does not change this: a group that spans nodes takes the same
    direct path with or without it.

    Tokens are 2-D: dispatch takes x as [num_tokens, hidden] (pass x.view(-1, hidden)
    for [batch, seq, hidden] activations) and combine returns that shape. A top-k id
    of -1 or outside [0, num_experts) is ignored. An expert repeated within one token's
    top-k is delivered in each of its slots.
    """

    # Single node unless the constructor finds that the group spans nodes.
    internode = False

    def __init__(self, group, num_max_tokens_per_rank, hidden,
                 num_experts=None, num_topk=None,
                 deterministic=False, allow_hybrid_mode=False,
                 allow_multiple_reduction=False,
                 prefer_overlap_with_compute=False, sl_idx=0,
                 num_allocated_qps=0, explicitly_destroy=False,
                 num_gpu_timeout_secs=100, num_cpu_timeout_secs=100, *,
                 allow_internode=False, **kwargs):
        # Standard callers pass True for both, so refusing them outright would
        # leave the standard invocation unable to run at all.
        #
        # hybrid mode: on a single node there is no scale-out leg, so
        # num_scaleout_ranks is 1 and every hybrid branch degenerates to the
        # pure scale-up path. Across nodes this package has only the direct
        # internode path, which the group takes, given allow_internode, with or
        # without the flag, and the domain stays (1, num_ranks).
        #
        # multiple reduction: the expanded combine has to apply the per-rank
        # grouped reduction before sending, instead of shipping one row per
        # (token, expert). Implemented; see combine().
        self.allow_multiple_reduction = bool(allow_multiple_reduction)
        self.allow_hybrid_mode = bool(allow_hybrid_mode)
        # The internode path is taken when the group spans more than one node and every rank
        # opted in. Decided before the unique-id broadcast and ep_create_nodes, so a
        # refusal reaches every rank before any of them waits on a peer. ep_configure checks
        # node_size against RCCL's LSA team, which RCCL builds from the same host grouping.
        opt_in = bool(allow_internode)
        node_size = _node_size(group, opt_in)
        world = dist.get_world_size(group)
        self.internode = node_size < world
        if self.internode and dist.get_rank(group) == 0:
            print(f"[rccl_ep] ElasticBuffer: the group spans {world // node_size} nodes of {node_size} ranks "
                  f"and uses the internode send/recv path", file=sys.stderr, flush=True)

        self.group = group
        self.rank_idx = dist.get_rank(group)
        self.num_ranks = dist.get_world_size(group)
        self.scaleup_rank_idx = self.rank_idx
        self.scaleout_rank_idx = 0
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_experts = num_experts
        self.num_topk = num_topk
        self.deterministic = deterministic
        self.num_allocated_qps = 0        # LSA path uses no QPs
        self.explicitly_destroy = explicitly_destroy
        self._configured = None

        lib = _lib()
        n = lib.ep_unique_id_size()
        buf = ctypes.create_string_buffer(n)
        # Unchecked, a failure here broadcasts the zero-filled buffer and every
        # rank hangs inside ncclCommInitRank on an id that is not one.
        if self.rank_idx == 0 and lib.ep_get_unique_id(buf) != 0:
            raise RuntimeError("ep_get_unique_id failed")
        # The bootstrap group may be gloo (CPU-only) or nccl (GPU-only), and
        # neither accepts the other's tensors, so follow the backend.
        t = torch.frombuffer(bytearray(buf.raw), dtype=torch.uint8).clone()
        t = t.cuda() if dist.get_backend(group) != "gloo" else t.cpu()
        # `group_src=0` names rank 0 *within* group, matching the rank_idx == 0
        # source check above. `src=0` is a global rank: torch raises on an EP
        # subgroup that excludes global rank 0, and on one that holds it at a
        # non-zero group index the zero-filled buffer wins the broadcast and
        # every rank calls ncclCommInitRank on a non-id -- the hang above.
        dist.broadcast(t, group_src=0, group=group)
        t = t.cpu()
        raw = bytes(bytearray(t.tolist()))

        # node_size is the whole group on a single node, where ep_create_nodes is ep_create.
        # The window, its views and the devComm live on this device (see _check_device).
        self._device = torch.cuda.current_device()
        self._h = lib.ep_create_nodes(self.rank_idx, self.num_ranks, raw,
                                      num_max_tokens_per_rank, hidden, self._device, node_size)
        if not self._h:
            raise RuntimeError("ep_create failed")

    # ---- informational -------------------------------------------------
    def get_logical_domain_size(self, *a, **k):
        return (1, self.num_ranks)          # (scaleout, scaleup)

    def get_theoretical_num_sms(self, *a, **k):
        # Measured on gfx950: peer-copy bandwidth is flat at ~6.0-6.7 GB/s per
        # CU up to 64 CUs, and dispatch reaches 81% of the achievable ceiling
        # at 128 total CTAs, which is where it stops improving. Constants
        # fitted on Hopper would under-provision here by roughly 2x.
        #
        # This is a TOTAL CTA budget across the grid, which is how num_sms is
        # defined here and how ep_dispatch divides it up.
        return 128

    def get_theoretical_num_qps(self, *a, **k):
        return 0

    def capture(self):
        ev = torch.cuda.Event()
        ev.record()
        return EventOverlap(ev)

    def barrier(self):
        # Before the first dispatch the handle is unconfigured, so the C side
        # returns -1 without launching anything. Swallowing that would let the
        # caller believe the ranks had rendezvoused.
        self._check_device()
        if _lib().ep_barrier(self._h, torch.cuda.current_stream().cuda_stream) != 0:
            raise RuntimeError("ep_barrier failed")

    def destroy(self):
        if getattr(self, "_h", None):
            _lib().ep_destroy(self._h)
            self._h = None

    # ---- internals -------------------------------------------------------
    def _check_device(self):
        """RuntimeError unless the current device is the one this buffer was built on.

        The window, its peer views and the devComm live on that device, and the data path
        launches on the current device's stream, so from another device it would run against
        another GPU's window. Checked first, it also makes the input checks' current device the
        buffer's own."""
        cur = torch.cuda.current_device()
        if cur != self._device:
            raise RuntimeError(f"this buffer was built on cuda:{self._device}, but the current device "
                               f"is cuda:{cur}; call torch.cuda.set_device({self._device}) first")

    def _check_tokens(self, x, x_sf, topk_idx, topk_weights):
        """Check a dispatch's inputs before anything is allocated or launched; ValueError if not.

        Tokens are 2-D: x is [num_tokens, hidden] on the current device (a caller holding
        [batch, seq, hidden] passes x.view(-1, hidden)), bf16, or for an fp8 dispatch a 1-byte
        float8 e4m3 dtype with x_sf a floating-point [num_tokens, ceil(hidden / 128)] tensor, one
        scale per 128-element block, which the kernels take as float32. topk_idx is an integer
        [num_tokens, num_topk] tensor on that device, and topk_weights, when given, has its shape."""
        if not isinstance(x, torch.Tensor) or x.dim() != 2 or x.shape[1] != self.hidden:
            raise ValueError(f"x must be 2-D [num_tokens, {self.hidden}] (reshape with "
                             f".view(-1, {self.hidden})), got {_desc(x)}")
        _on_current_device(x, "x")
        n = x.shape[0]
        if x_sf is None:
            if x.dtype != torch.bfloat16:
                raise ValueError(f"x must be bfloat16, or an (fp8 x, x_sf) tuple, got {x.dtype}")
        else:
            if x.dtype not in _FP8_DTYPES:
                raise ValueError(f"an fp8 dispatch's x must be one of {_FP8_DTYPES}, got {x.dtype}")
            sf_shape = (n, (self.hidden + 127) // 128)
            if (not isinstance(x_sf, torch.Tensor) or not x_sf.is_floating_point()
                    or tuple(x_sf.shape) != sf_shape):
                raise ValueError(f"x_sf must be a floating-point {list(sf_shape)} tensor, one scale "
                                 f"per 128-element block (other scale layouts are not supported), "
                                 f"got {_desc(x_sf)}")
            _on_current_device(x_sf, "x_sf")
        if (not isinstance(topk_idx, torch.Tensor) or topk_idx.dim() != 2 or topk_idx.shape[0] != n
                or topk_idx.dtype not in _INT_DTYPES):
            raise ValueError(f"topk_idx must be an integer [{n}, num_topk] tensor, "
                             f"got {_desc(topk_idx)}")
        _on_current_device(topk_idx, "topk_idx")
        if topk_weights is not None:
            if (not isinstance(topk_weights, torch.Tensor)
                    or tuple(topk_weights.shape) != tuple(topk_idx.shape)):
                raise ValueError(f"topk_weights must have topk_idx's shape "
                                 f"{tuple(topk_idx.shape)}, got {_desc(topk_weights)}")
            _on_current_device(topk_weights, "topk_weights")

    def _configure(self, num_experts, num_topk):
        key = (num_experts, num_topk)
        if self._configured == key:
            return
        # A failed ep_configure has already released the old window on the C
        # side, so keeping the stale key here would short-circuit a retry at the
        # previous shape and leave dispatch running against no window at all.
        self._configured = None
        if _lib().ep_configure(self._h, num_experts, num_topk) != 0:
            raise RuntimeError(f"ep_configure({num_experts}, {num_topk}) failed")
        self._configured = key
        self.num_experts, self.num_topk = num_experts, num_topk

    def _inter_counts(self, h, stream):
        """Internode: exchange the plan's send counts (ep_inter_counts, one host sync) and
        keep [sendc, recvc] on the handle, where every later call on it binds them."""
        R = self.num_ranks
        out = (ctypes.c_int32 * (2 * R))()
        if _lib().ep_inter_counts(self._h, h.sendc.data_ptr(), ctypes.addressof(out), stream) != 0:
            raise RuntimeError("ep_inter_counts failed")
        h.inter_sendc = (ctypes.c_int32 * R)(*out[:R])
        h.inter_recvc = (ctypes.c_int32 * R)(*out[R:])

    def _inter_bind(self, h):
        """Internode: bind the handle's counts and plan for the dispatch or combine that
        follows -- the transport posts receives of exactly these sizes."""
        if not self.internode:
            return
        if _lib().ep_inter_bind(self._h, ctypes.addressof(h.inter_sendc),
                                ctypes.addressof(h.inter_recvc), h.send_list.data_ptr(),
                                h.num_tokens) != 0:
            raise RuntimeError("ep_inter_bind failed")

    @property
    def num_local_experts(self):
        return self.num_experts // self.num_ranks

    def _expert_metadata(self, h, counts, expert_alignment):
        """Fill in the two different per-expert prefix sums the handle reports.

        They are genuinely different quantities: the plain handle reports a
        prefix over ALIGNED counts (there is no expanded tensor, so the numbers
        only describe how a consumer would lay one out), while the expanded
        handle reports the end of each expert's REAL rows inside the tensor that
        was actually produced.
        """
        cl = counts.tolist()
        aligned = [_align(c, expert_alignment) for c in cl]
        h.num_recv_tokens_per_expert_list = aligned
        h.expert_counts = counts
        if h.expanded:
            psum, acc = [], 0
            for c, a in zip(cl, aligned):
                psum.append(acc + c)
                acc += a
        else:
            psum, acc = [], 0
            for a in aligned:
                acc += a
                psum.append(acc)
        h.psum_num_recv_tokens_per_expert = torch.tensor(
            psum, dtype=torch.int32, device="cuda")

    # ---- data path -------------------------------------------------------
    def dispatch(self, x, topk_idx=None, topk_weights=None,
                 num_max_tokens_per_rank=None, num_experts=None,
                 num_sms=0, num_qps=0, expert_alignment=1,
                 async_with_compute_stream=0, allocate_on_comm_stream=0,
                 do_handle_copy=1, do_cpu_sync=1,
                 do_expand=False, use_tma_aligned_col_major_sf=False,
                 do_zero_padding=False, handle=None,
                 cumulative_local_expert_recv_stats=None,
                 previous_event=None, **kwargs):
        lib = _lib()
        self._check_device()
        use_fp8 = isinstance(x, tuple)
        x, x_sf = x if use_fp8 else (x, None)
        if use_fp8 and x_sf is None:
            raise ValueError("an (x, x_sf) tuple is an fp8 dispatch and needs x_sf; pass a bf16 x "
                             "on its own")
        cached = handle is not None
        # The plan, the window and recv_src_metadata are all laid out at the constructor's
        # capacity, so a per-call value can only repeat it.
        if (num_max_tokens_per_rank is not None
                and num_max_tokens_per_rank != self.num_max_tokens_per_rank):
            raise ValueError(f"num_max_tokens_per_rank={num_max_tokens_per_rank}, but this buffer "
                             f"was built for {self.num_max_tokens_per_rank}; leave it out")

        # `async_with_compute_stream` and `allocate_on_comm_stream` are accepted
        # for API compatibility and ignored: the data path is synchronous on the
        # caller's stream rather than overlapped on a private comm stream.
        if previous_event is not None:
            previous_event.current_stream_wait()
        stream = torch.cuda.current_stream().cuda_stream

        if cached:
            # A cached call replays the handle's plan verbatim, so everything the
            # plan encodes has to come from the handle. The routing in particular:
            # combine() reads it back as handle.topk_idx_i32, so re-deriving it
            # here from a caller-supplied tensor would let dispatch and combine
            # disagree about which rank owns a token, with no shape change and no
            # error to signal it.
            if topk_idx is not None and topk_idx is not handle.topk_idx:
                raise ValueError(
                    "cached dispatch replays the handle's routing; pass "
                    "topk_idx=None")
            if num_experts is not None and num_experts != handle.num_experts:
                raise ValueError(f"cached dispatch: num_experts={num_experts}, but the handle "
                                 f"was built with {handle.num_experts}; leave it out to reuse "
                                 f"the handle's")
            topk_idx = handle.topk_idx
            # The expert count it was planned for, not the buffer's latest: another layer's
            # dispatch may have configured the window for its own since.
            num_experts = handle.num_experts
            # Same reasoning for the alignment it was built with.
            expert_alignment = handle.expert_alignment
        if num_experts is None:
            num_experts = self.num_experts
            if num_experts is None:
                raise ValueError(
                    "num_experts must be passed to dispatch() or to the "
                    "ElasticBuffer constructor")
        if topk_idx is None:
            raise ValueError("an uncached dispatch needs topk_idx")
        self._check_tokens(x, x_sf, topk_idx, topk_weights)

        num_tokens = x.shape[0]
        # The plan tensors are shaped (num_ranks, plan-time num_tokens) and the
        # dispatch kernel strides send_list by the num_tokens it is passed, so a
        # replay at a different token count reads the wrong rows -- and combine()
        # would then size its output from the handle's count, not this call's.
        # Refreshing handle.num_tokens would not help; the stride is already baked
        # into the plan, so the only sound answer is to refuse.
        if cached and num_tokens != handle.num_tokens:
            raise ValueError(
                f"cached dispatch has {num_tokens} tokens, but its handle was "
                f"built for {handle.num_tokens}")
        if num_tokens > self.num_max_tokens_per_rank:
            raise ValueError(
                f"num_tokens {num_tokens} exceeds num_max_tokens_per_rank "
                f"{self.num_max_tokens_per_rank}")

        num_topk = topk_idx.shape[1]
        self._configure(num_experts, num_topk)

        x = x.contiguous()
        x_sf = x_sf.contiguous().float() if x_sf is not None else None
        # Cached: the handle's own int32 copy, so dispatch pushes exactly the
        # routing combine() will reduce against. Also saves a cast per replay.
        if cached:
            ti32 = handle.topk_idx_i32
        elif topk_idx.dtype == torch.int64:
            # The cast would truncate an id past the int32 range onto a valid expert; clamped
            # first, every id outside [0, num_experts) stays outside it, which the library ignores.
            ti32 = topk_idx.clamp(-1, num_experts).to(torch.int32).contiguous()
        else:
            ti32 = topk_idx.to(torch.int32).contiguous()
        tw = (topk_weights if topk_weights is not None
              else torch.zeros(topk_idx.shape, dtype=torch.float32,
                               device=x.device)).to(torch.float32).contiguous()

        # Routing plan. Reused verbatim on a cached call, which is what makes the
        # replay bit-identical rather than merely equivalent.
        if cached:
            h, slot, sendc = handle, handle.slot, handle.sendc
            send_list = handle.send_list
        else:
            h = EPHandle()
            h.num_tokens = num_tokens
            h.expert_alignment = expert_alignment
            h.num_experts = num_experts
            # do_handle_copy is observable: callers compare data_ptr identity.
            h.topk_idx = topk_idx.clone() if do_handle_copy else topk_idx
            h.topk_idx_i32 = ti32
            slot = torch.empty((self.num_ranks, num_tokens), dtype=torch.int32, device=x.device)
            # Dense slot -> token map, so the send kernel skips no iterations.
            send_list = torch.empty((self.num_ranks, num_tokens), dtype=torch.int32, device=x.device)
            sendc = torch.empty((self.num_ranks,), dtype=torch.int32, device=x.device)
            if lib.ep_plan(self._h, ti32.data_ptr(), num_tokens, slot.data_ptr(),
                           send_list.data_ptr(), sendc.data_ptr(), stream) != 0:
                raise RuntimeError("ep_plan failed")
            h.slot, h.sendc, h.send_list = slot, sendc, send_list
            if self.internode:
                self._inter_counts(h, stream)

        cap = self.num_ranks * self.num_max_tokens_per_rank
        if self.internode:
            # The count exchange put the receive total on the host, so size outputs to it: a
            # slice of a window-capacity buffer would keep the whole buffer alive while the
            # caller holds it. At least one row, so a rank that receives nothing still passes
            # valid pointers.
            cap = max(1, sum(h.inter_recvc))
        hidden_sf = (self.hidden + 127) // 128
        rx = (torch.empty((cap, self.hidden), dtype=x.dtype, device=x.device)
              if use_fp8 else
              torch.empty((cap, self.hidden), dtype=torch.bfloat16, device=x.device))
        rsf = torch.empty((cap, hidden_sf), dtype=torch.float32, device=x.device) if use_fp8 else None
        rtk = torch.empty((cap, num_topk), dtype=torch.int32, device=x.device)
        rtw = torch.empty((cap, num_topk), dtype=torch.float32, device=x.device)
        rsrc = torch.empty((cap,), dtype=torch.int32, device=x.device)

        self._inter_bind(h)
        n = lib.ep_dispatch(self._h, x.data_ptr(), _ptr(x_sf), ti32.data_ptr(), tw.data_ptr(),
                            num_tokens, send_list.data_ptr(), sendc.data_ptr(),
                            1 if use_fp8 else 0, num_sms,
                            rx.data_ptr(), _ptr(rsf), rtk.data_ptr(), rtw.data_ptr(),
                            rsrc.data_ptr(), stream)
        if n < 0:
            raise RuntimeError("ep_dispatch failed")

        rx, rsf = rx[:n], (rsf[:n] if use_fp8 else None)
        rtk, rtw, rsrc = rtk[:n], rtw[:n], rsrc[:n]
        h.num_recv, h.recv_topk_idx = n, rtk

        # Per-source-rank prefix sum.
        rc = torch.empty((self.num_ranks,), dtype=torch.int32, device=x.device)
        if lib.ep_recv_counts(self._h, rc.data_ptr(), stream) != 0:
            raise RuntimeError("ep_recv_counts failed")
        h.psum_num_recv_tokens_per_scaleup_rank = torch.cumsum(rc, 0).to(torch.int32)
        h.dst_buffer_slot_idx = slot

        epr = self.num_local_experts
        counts = torch.zeros((epr,), dtype=torch.int32, device=x.device)

        if not do_expand:
            if lib.ep_expert_counts(self._h, rtk.data_ptr(), n,
                                    counts.data_ptr(), stream) != 0:
                raise RuntimeError("ep_expert_counts failed")
            h.expanded = False
            self._expert_metadata(h, counts, expert_alignment)
            # recv_src_metadata: column 0 is src_token_global_idx (the only
            # column callers rely on); column 1 carries the source rank,
            # and the remaining num_topk columns are the expand map, absent here.
            meta = torch.empty((n, 2 + num_topk), dtype=torch.int32, device=x.device)
            meta[:, 0] = rsrc
            meta[:, 1] = rsrc // self.num_max_tokens_per_rank
            meta[:, 2:] = -1
            h.recv_src_metadata = meta
            if cumulative_local_expert_recv_stats is not None:
                cumulative_local_expert_recv_stats += counts
            out_x = (rx, rsf) if use_fp8 else rx
            return out_x, rtk.to(topk_idx_t), rtw, h, EventOverlap()

        # ---- expanded layout ------------------------------------------------
        offsets = torch.empty((epr,), dtype=torch.int32, device=x.device)
        psum = torch.empty((epr,), dtype=torch.int32, device=x.device)
        hist = torch.empty((max(n, 1), epr), dtype=torch.int32, device=x.device)
        row_map = torch.empty((n, num_topk), dtype=torch.int32, device=x.device)
        rows = lib.ep_expand_build(self._h, rtk.data_ptr(), n, expert_alignment,
                                   counts.data_ptr(), offsets.data_ptr(), psum.data_ptr(),
                                   hist.data_ptr(), row_map.data_ptr(), stream)
        if rows < 0:
            raise RuntimeError("ep_expand_build failed")

        ex = (torch.empty((rows, self.hidden), dtype=x.dtype, device=x.device)
              if use_fp8 else
              torch.empty((rows, self.hidden), dtype=torch.bfloat16, device=x.device))
        ew = torch.empty((rows,), dtype=torch.float32, device=x.device)
        esf, sf_rs, sf_cs = None, 0, 0
        if use_fp8:
            if use_tma_aligned_col_major_sf:
                # No TMA on AMD, but the column-major layout is still what a
                # downstream GEMM wants, so it is produced rather than ignored:
                # a [hidden_sf, rows] allocation viewed transposed.
                esf = torch.empty((hidden_sf, rows), dtype=torch.float32, device=x.device).t()
                sf_rs, sf_cs = 1, rows
            else:
                esf = torch.empty((rows, hidden_sf), dtype=torch.float32, device=x.device)
                sf_rs, sf_cs = hidden_sf, 1

        if lib.ep_expand_scatter(self._h, 1 if use_fp8 else 0,
                                 rx.data_ptr(), _ptr(rsf), rtw.data_ptr(),
                                 row_map.data_ptr(), n,
                                 ex.data_ptr(), _ptr(esf), sf_rs, sf_cs, ew.data_ptr(),
                                 1 if do_zero_padding else 0, expert_alignment,
                                 counts.data_ptr(), offsets.data_ptr(),
                                 num_sms, stream) != 0:
            raise RuntimeError("ep_expand_scatter failed")

        h.expanded = True
        h.row_map, h.expert_offsets, h.num_expanded_rows = row_map, offsets, rows
        self._expert_metadata(h, counts, expert_alignment)
        meta = torch.empty((n, 2 + num_topk), dtype=torch.int32, device=x.device)
        meta[:, 0] = rsrc
        meta[:, 1] = rsrc // self.num_max_tokens_per_rank
        meta[:, 2:] = row_map
        h.recv_src_metadata = meta
        if cumulative_local_expert_recv_stats is not None:
            cumulative_local_expert_recv_stats += counts
        out_x = (ex, esf) if use_fp8 else ex
        # Expanded dispatch returns no per-row top-k indices: a row IS an
        # (expert, token) pair, so the index would be a constant per run.
        return out_x, None, ew, h, EventOverlap()

    def combine(self, x, handle, topk_weights=None, bias=None,
                num_sms=0, num_qps=0, async_with_compute_stream=0,
                allocate_on_comm_stream=0, previous_event=None, **kwargs):
        self._check_device()
        if handle is None:
            raise ValueError("combine requires the handle returned by dispatch")
        # The plan addresses the window by its expert-to-rank map and top-k width, so a window
        # since re-sized for another shape would reduce into the wrong rows.
        shape = (handle.num_experts, handle.topk_idx_i32.shape[1])
        if self._configured != shape:
            raise ValueError(f"this handle was dispatched for (num_experts, num_topk) = {shape}, "
                             f"but the window is now configured for {self._configured}; combine "
                             f"before dispatching another shape, or replay the handle first")
        # x is 2-D bf16 [rows, hidden] with the rows the handle implies: one per received token,
        # or one per expanded row.
        if (not isinstance(x, torch.Tensor) or x.dim() != 2 or x.shape[1] != self.hidden
                or x.dtype != torch.bfloat16):
            raise ValueError(f"x must be bfloat16 [rows, {self.hidden}], got {_desc(x)}")
        _on_current_device(x, "x")
        rows = handle.num_expanded_rows if handle.expanded else handle.num_recv
        if x.shape[0] != rows:
            raise ValueError(f"x has {x.shape[0]} rows, but this handle's combine reads {rows}")
        # The kernel reads one weight per expanded row, or num_topk per received token: what
        # dispatch returned for this handle.
        if topk_weights is not None:
            w_shape = (rows,) if handle.expanded else (rows, shape[1])
            if (not isinstance(topk_weights, torch.Tensor) or not topk_weights.is_floating_point()
                    or tuple(topk_weights.shape) != w_shape):
                raise ValueError(f"topk_weights must be a floating-point {list(w_shape)} tensor, as "
                                 f"dispatch returned it for this handle, got {_desc(topk_weights)}")
            _on_current_device(topk_weights, "topk_weights")
        lib = _lib()
        # See dispatch(): the comm-stream arguments are accepted and ignored.
        if previous_event is not None:
            previous_event.current_stream_wait()
        stream = torch.cuda.current_stream().cuda_stream
        num_tokens = handle.num_tokens
        x = x.contiguous()
        b0, b1 = (bias, None)
        if isinstance(bias, tuple):
            b0, b1 = bias
        b0 = _bias(b0, "bias0", num_tokens, self.hidden)
        b1 = _bias(b1, "bias1", num_tokens, self.hidden)
        in_w = topk_weights.contiguous().float() if topk_weights is not None else None

        out = torch.empty((num_tokens, self.hidden), dtype=torch.bfloat16, device=x.device)
        out_w = (torch.empty((num_tokens, self.num_topk), dtype=torch.float32, device=x.device)
                 if in_w is not None else None)

        # What each rank writes into the window:
        #   not expanded                      -> 1, one reduced row per token
        #   expanded, multiple reduction off  -> 0, one row per (slot, k)
        #   expanded, multiple reduction on   -> 1, reduced from the expanded
        #                                        input inside the kernel
        grouped = 1 if (not handle.expanded or self.allow_multiple_reduction) else 0
        # The column slice is strided, so .contiguous() really copies. Bind it:
        # inline, the copy is dropped as soon as data_ptr() returns and the
        # allocator can hand the block out again before the kernel reads it.
        recv_src = handle.recv_src_metadata[:, 0].contiguous()
        self._inter_bind(handle)
        rc = lib.ep_combine(self._h, x.data_ptr(), _ptr(in_w),
                            _ptr(handle.row_map) if handle.expanded else 0,
                            handle.recv_topk_idx.data_ptr(),
                            recv_src.data_ptr(),
                            handle.num_recv,
                            handle.topk_idx_i32.data_ptr(), num_tokens,
                            _ptr(b0), _ptr(b1), grouped,
                            out.data_ptr(), _ptr(out_w), num_sms, stream)
        if rc != 0:
            raise RuntimeError("ep_combine failed")
        return out, out_w, EventOverlap()
