"""Static instruction counts for one function of an AMDGPU .s file (clang -S).

kernel_metrics() returns the standard metric dict (METRICS) that the golden files
check. It is built from analyze() (loops, memory operations, store-draining waits),
analyze_tdm_deep_loop() (LDS reads of the TDM deep loop) and the compiler's resource
comments and metadata. The asm is walked in text order, following forward branches,
with LLVM's verbose-asm loop comments; counts are per instruction in the text, not
per executed instruction.
"""

from __future__ import annotations

import collections
import fnmatch
import re

# Defaults of kernel_metrics()'s parameters, which a golden entry's "params" override.
# A loop with this many vector stores in its body is a store loop: bcast() and the LL
# store loops unroll their peer loop by 8.
MIN_LOOP_STORES = 8
# LDS reads issued and drained in groups this small do not hide LDS latency.
SERIAL_GROUP = 2

# name: meaning. Counts are instructions in the text; loop_* count those inside loops.
METRICS = {
    "loops": "loop headers",
    "vmem_loads": "vector memory loads (global/flat/buffer/scratch, returning atomics)",
    "vmem_stores": "vector memory stores (and non-returning atomics)",
    "smem_loads": "scalar memory loads (s_load, s_buffer_load)",
    "smem_stores": "scalar memory stores",
    "lds_loads": "LDS reads (ds_load, ds_read)",
    "lds_stores": "LDS writes (ds_store, ds_write)",
    "loop_vmem_loads": "vmem_loads inside loops",
    "loop_vmem_stores": "vmem_stores inside loops",
    "loop_smem_loads": "smem_loads inside loops",
    "loop_smem_stores": "smem_stores inside loops",
    "loop_lds_loads": "lds_loads inside loops",
    "loop_lds_stores": "lds_stores inside loops",
    "loop_store_drain_waits": "waits inside loops that retire a store or an in-loop load",
    "store_loops": "loops with >= min_loop_stores vector stores of their own",
    "store_loop_max_vmem_loads": "most vector loads in one store loop (None without a store loop)",
    "tdm_loads": "tensor_load_to_lds",
    "tdm_loop_loops": "loops in the TDM deep loop (0 without a TDM path)",
    "tdm_loop_tdm_loads": "tensor_load_to_lds in the TDM deep loop",
    "tdm_loop_lds_reads": "LDS reads in the TDM deep loop",
    "tdm_loop_lds_serialized": "of those, reads issued and drained in groups <= serial_group",
    "tdm_loop_scratch": "scratch (spill) accesses in the TDM deep loop",
    "calls": "call instructions (counts assume full inlining)",
    "vgpr": "VGPRs (NumVgprs)",
    "sgpr": "SGPRs (TotalNumSgprs)",
    "vgpr_spill": "VGPR spills (.vgpr_spill_count)",
    "sgpr_spill": "SGPR spills (.sgpr_spill_count)",
    "scratch": "scratch bytes per lane (ScratchSize)",
    "occupancy": "waves per SIMD (Occupancy)",
}

_MEM_METRICS = [
    f"{where}{cls}_{kind}"
    for where in ("", "loop_")
    for cls in ("vmem", "smem", "lds")
    for kind in ("loads", "stores")
]

_INSN_RE = re.compile(r"^\s+([a-z_][a-z0-9_]*)(.*)$")
_LABEL_RE = re.compile(r"^(?:\.L(BB\d+_\d+)|; %bb\.\d+):")
_COMMENT_RE = re.compile(r"^\s*;")
# LLVM verbose-asm loop comments on and after a block's label.
_HEADER_RE = re.compile(r"This (?:Inner )?Loop Header: Depth=\d+")
_IN_LOOP_RE = re.compile(r"in Loop: Header=(BB\d+_\d+) Depth=\d+")
_PARENT_RE = re.compile(r"Parent Loop (BB\d+_\d+) Depth=\d+")
_VMEM_RE = re.compile(r"^(global|flat|buffer|scratch)_(load|store|atomic)")
_ATOMIC_RETURN_RE = re.compile(r"\b(glc|sc0)\b|TH_ATOMIC_RETURN")
_SMEM_RE = re.compile(r"^s_(?:buffer_)?(load|store)_")
_LDS_RE = re.compile(r"^ds_(load|read|store|write)")
_LDS_READ_RE = re.compile(r"^ds_(load|read)")
_VMCNT_RE = re.compile(r"vmcnt\((\d+)\)")
# s_swappc_b64 and s_call_b64, which gfx1250 prints as s_swap_pc_i64 and s_call_i64.
# s_setpc_b64 (s_set_pc_i64) is a return, tail call or long branch, not a call.
_CALL_RE = re.compile(r"^s_(swappc_b64|call_b64|swap_pc_i64|call_i64)$")
_FUNCTION_RE = re.compile(r"^\s*\.type\s+([^,\s]+),@function", re.M)
_MANGLED_RE = re.compile(r"_Z(\d+)")
_TARGET_RE = re.compile(r"\.L(BB\d+_\d+)\b")
# Instructions after which control does not fall through to the next block.
_NO_FALLTHROUGH = {"s_branch", "s_endpgm", "s_setpc_b64", "s_set_pc_i64"}


def _vmem_kind(op, operands):
    """'load', 'store' or None. A returning atomic counts as a load."""
    m = _VMEM_RE.match(op)
    if not m:
        return None
    if m.group(2) == "atomic":
        return "load" if _ATOMIC_RETURN_RE.search(operands) else "store"
    return m.group(2)


def _mem_class(op, operands):
    """('vmem' | 'smem' | 'lds', 'load' | 'store') or None."""
    kind = _vmem_kind(op, operands)
    if kind:
        return "vmem", kind
    m = _SMEM_RE.match(op)
    if m:
        return "smem", m.group(1)
    m = _LDS_RE.match(op)
    if m:
        return "lds", "load" if m.group(1) in ("load", "read") else "store"
    return None


def function_name(symbol: str) -> str:
    """The name of a plain C++ function from its Itanium symbol, else the symbol."""
    m = _MANGLED_RE.match(symbol)
    if m:
        start = m.end()
        return symbol[start : start + int(m.group(1))]
    return symbol


def find_functions(asm: str, pattern: str) -> dict[str, str]:
    """{name: symbol} of the functions whose name or symbol matches the glob `pattern`."""
    found = {}
    for sym in _FUNCTION_RE.findall(asm):
        name = function_name(sym)
        if fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(sym, pattern):
            found[name] = sym
    return found


def _function_body(asm, symbol):
    """Lines of `symbol`'s body in the .s text, or None if it is absent."""
    body = None
    for line in asm.splitlines():
        if body is None:
            if line.startswith(symbol + ":"):
                body = []
        elif line.startswith(".Lfunc_end"):
            return body
        else:
            body.append(line)
    return body


def _loop_instructions(body):
    """Parse the loop comments and block labels of a function body.

    Returns [(innermost loop or None, op, operands)] per instruction, {loop: parent
    loop or None}, {loop: index of the first instruction after its header's label}
    and {index: labels of the blocks that start there}.
    """
    insns, parent, parents, headers = [], {}, [], {}
    starts = collections.defaultdict(list)
    loop = block = None
    for line in body:
        label = _LABEL_RE.match(line)
        if label:
            block, loop, parents = label.group(1), None, []
            if block:
                starts[len(insns)].append(block)
        elif not _COMMENT_RE.match(line):
            insn = _INSN_RE.match(line)
            if insn:
                insns.append((loop, insn.group(1), insn.group(2).strip()))
            continue
        # The block's label line and the comment lines that follow it.
        parent_match = _PARENT_RE.search(line)
        if parent_match:
            parents.append(parent_match.group(1))
        in_loop_match = _IN_LOOP_RE.search(line)
        if _HEADER_RE.search(line) and block:
            loop = block
            parent[block] = parents[-1] if parents else None
            headers[block] = len(insns)
        elif in_loop_match:
            loop = in_loop_match.group(1)
    return insns, parent, headers, starts


def _wait_keep(op, operands, counter):
    """What an s_wait_* leaves outstanding on `counter`, or None if it is not waited on.

    s_wait_{load,store}cnt_dscnt pack load/storecnt in SIMM16[13:8], dscnt in [5:0].
    """
    counters = op.split("_")[2:] if op.startswith("s_wait_") else []
    if counter not in counters:
        return None
    imm = int(operands.split(";")[0].split(",")[0].strip(), 0)
    shift = 8 if len(counters) == 2 and counter != "dscnt" else 0
    return (imm >> shift) & 0x3F


def _retire(queue, keep):
    """Pop what a wait leaving `keep` outstanding retires: in issue order, all but the newest."""
    n = max(0, len(queue) - keep)
    retired = queue[:n]
    del queue[:n]
    return retired


def _merge(states):
    """The vector memory events in flight where the paths of `states` join.

    Events are kept oldest first per counter: "vm" (gfx9 vmcnt, True for a store),
    "load" (gfx12 loadcnt, True for a load issued in a loop) and "store" (gfx12
    storecnt). A wait retires the same number of oldest events on every path, so the
    paths are aligned at their newest event, and an event is True if it is on any path.
    """
    merged = {}
    for key in ("vm", "load", "store"):
        queues = [state[key] for state in states]
        n = max(map(len, queues), default=0)
        merged[key] = [False] * n
        for queue in queues:
            for k, event in enumerate(queue, n - len(queue)):
                merged[key][k] |= event
    return merged


def _step(state, op, operands, in_loop):
    """Apply one instruction to the events in flight.

    Returns True for a wait that holds back the stores: on gfx9 an s_waitcnt vmcnt(N)
    that retires a store (loads and stores share vmcnt and retire in issue order), on
    gfx12 an s_wait_storecnt* that retires a store or an s_wait_loadcnt* that retires
    a load issued inside a loop.
    """
    kind = _vmem_kind(op, operands)
    if kind == "store":
        state["vm"].append(True)
        state["store"].append(True)
    elif kind == "load":
        state["vm"].append(False)
        state["load"].append(in_loop)
    elif op == "s_waitcnt":
        vmcnt = _VMCNT_RE.search(operands)
        return bool(vmcnt) and any(_retire(state["vm"], int(vmcnt.group(1))))
    else:
        stall = False
        for key in ("load", "store"):
            keep = _wait_keep(op, operands, key + "cnt")
            stall |= keep is not None and any(_retire(state[key], keep))
        return stall
    return False


def _branch_target(op, operands):
    """The block an s_branch or s_cbranch_* jumps to, or None."""
    if op == "s_branch" or op.startswith("s_cbranch_"):
        target = _TARGET_RE.match(operands)
        return target.group(1) if target else None
    return None


def _flow(insns, starts, indices, seeds):
    """Walk insns[i] for `indices` (ascending) with the vector memory events in flight.

    A block starts with the events of the block before it in the text, unless that one
    ends in a jump or was skipped, merged with those of every earlier branch to it, so
    a wait on one side of an if/else does not retire a store of the other side. At a
    loop header, `seeds` {index: (vmcnt, storecnt) stores} adds the stores that the
    previous iteration leaves in flight. Returns the indices of the waits that hold
    back the stores (_step) and {target index: [events at each branch back to it]}.
    """
    label_at = {label: i for i, labels in starts.items() for label in labels}
    state, falls, prev = _merge([]), True, None
    pending, back, stalls = collections.defaultdict(list), {}, set()
    for i in indices:
        falls = falls and (prev is None or i == prev + 1)
        if i in starts:
            jumps = [s for label in starts[i] for s in pending.pop(label, [])]
            state = _merge(([state] if falls else []) + jumps)
            vm, store = seeds.get(i, (0, 0))
            state["vm"] += [True] * vm
            state["store"] += [True] * store
        loop, op, operands = insns[i]
        if _step(state, op, operands, loop is not None):
            stalls.add(i)
        label = _branch_target(op, operands)
        if label in label_at:
            copy = {key: list(events) for key, events in state.items()}
            if label_at[label] > i:
                pending[label].append(copy)
            else:
                back.setdefault(label_at[label], []).append(copy)
        falls, prev = op not in _NO_FALLTHROUGH, i
    return stalls, back


def _loop_nest(parent, root):
    nest = {root}
    while True:
        more = {c for c, p in parent.items() if p in nest} - nest
        if not more:
            return nest
        nest |= more


def _depth(parent, loop):
    depth = 0
    while parent.get(loop):
        loop, depth = parent[loop], depth + 1
    return depth


def _back_edge_seeds(insns, parent, headers, starts):
    """{header index: (vmcnt, storecnt) stores} that a loop's previous iteration leaves in flight.

    Each loop is walked once from its header, inner loops first so that their seeds
    apply in the walk of the outer one. One store is assumed in flight at the header if
    one is at a branch back to the header, or to a block of the loop laid out before it.
    A loop without stores, or whose stores are all waited for, leaves none. The blocks
    of a rotated loop laid out before its header are not walked: their stores are
    already in flight when the text-order walk reaches the header.
    """
    seeds = {}
    for loop in sorted(headers, key=lambda lp: -_depth(parent, lp)):
        head, nest = headers[loop], _loop_nest(parent, loop)
        body = [i for i in range(head, len(insns)) if insns[i][0] in nest]
        _, back = _flow(insns, starts, body, seeds)
        edges = [
            s
            for target, states in back.items()
            if target <= head and target < len(insns) and insns[target][0] in nest
            for s in states
        ]
        edge = _merge(edges)
        seeds[head] = (int(any(edge["vm"])), int(any(edge["store"])))
    return seeds


def analyze(asm: str, symbol: str) -> dict | None:
    """Count what `symbol` and its loops do, or return None if it is absent.

    Walks the asm in text order (_flow), with a loop's previous iteration seeded at its
    header (_back_edge_seeds). Returns a dict:
      loops        loop headers
      loop_stores  vector stores inside loops
      loop_loads   vector loads inside loops (lines)
      stall_waits  waits inside loops that hold back the stores (lines, see _step)
      calls        call instructions (lines); the counts need full inlining
      per_loop     {innermost loop: [vector stores, vector loads]}
      counts       {"<vmem|smem|lds>_<loads|stores>" and "loop_" ones: count}
    """
    body = _function_body(asm, symbol)
    if body is None:
        return None
    insns, parent, headers, starts = _loop_instructions(body)
    seeds = _back_edge_seeds(insns, parent, headers, starts)
    stalls, _ = _flow(insns, starts, range(len(insns)), seeds)
    res = {
        "loops": len(headers),
        "loop_stores": 0,
        "loop_loads": [],
        "stall_waits": [],
        "calls": [],
        "per_loop": collections.defaultdict(lambda: [0, 0]),
        "counts": collections.Counter(),
    }
    for i, (loop, op, operands) in enumerate(insns):
        in_loop = loop is not None
        text = f"{op} {operands}".rstrip()
        if _CALL_RE.match(op):
            res["calls"].append(text)
        mem = _mem_class(op, operands)
        if mem:
            res["counts"][f"{mem[0]}_{mem[1]}s"] += 1
            res["counts"][f"loop_{mem[0]}_{mem[1]}s"] += in_loop
        if in_loop and mem == ("vmem", "store"):
            res["loop_stores"] += 1
            res["per_loop"][loop][0] += 1
        elif in_loop and mem == ("vmem", "load"):
            res["loop_loads"].append(text)
            res["per_loop"][loop][1] += 1
        if in_loop and i in stalls:
            res["stall_waits"].append(text)
    return res


def _resources(asm, symbol):
    """VGPRs, SGPRs, occupancy and scratch bytes from the comments after `symbol`."""
    start = re.compile(r"^%s:" % re.escape(symbol), re.M).search(asm)
    end = asm.find("\n.Lfunc_end", start.end()) if start else -1
    names = {
        "vgpr": "NumVgprs",
        "sgpr": "TotalNumSgprs",
        "occupancy": "Occupancy",
        "scratch": "ScratchSize",
    }
    res = {}
    for key, name in names.items():
        found = re.compile(r"^; %s: (\d+)" % name, re.M).search(asm, max(end, 0))
        if found and end >= 0:
            res[key] = int(found.group(1))
    return res


def _spills(asm, symbol):
    """(VGPR, SGPR) spill counts from the amdhsa metadata of `symbol`, or None."""
    for entry in asm.split("\n  - "):
        if re.search(r"^\s*\.name:\s+%s$" % re.escape(symbol), entry, re.M):
            pat = r"\.%s_spill_count:\s+(\d+)"
            counts = [re.search(pat % k, entry) for k in ("vgpr", "sgpr")]
            return tuple(int(m.group(1)) if m else None for m in counts)
    return None


def analyze_tdm_deep_loop(
    asm: str, symbol: str, serial_group: int = SERIAL_GROUP
) -> dict | None:
    """Measure the TDM deep loop of `symbol`, or return None if it is absent.

    reduceDeep() with EnableTma stages each peer tile into LDS with
    tensor_load_to_lds, then every lane reads it back with ds_load. The deep loop
    is every loop that reads LDS and has a tensor_load_to_lds in its loop nest,
    with its child loops. The asm is walked in text order and DS events retire in
    issue order. Returns a dict:
      region_loops    loops in the deep loop (0 when the TDM path is absent)
      tdm_loads       tensor_load_to_lds in the deep loop (_all: in the kernel)
      lds_reads       LDS reads in the deep loop
      serialized      LDS reads issued in groups of <= serial_group, each group
                      waited for before the next read is issued
      loop_scratch    scratch (spill) accesses in the deep loop
    """
    body = _function_body(asm, symbol)
    if body is None:
        return None
    insns, parent, _, _ = _loop_instructions(body)
    reads_lds = {loop for loop, op, _ in insns if loop and _LDS_READ_RE.match(op)}
    has_tdm = {loop for loop, op, _ in insns if loop and op == "tensor_load_to_lds"}
    region = set()
    for loop in reads_lds:
        nest = _loop_nest(parent, loop)
        if nest & has_tdm:
            region |= nest
    keys = "tdm_loads tdm_loads_all lds_reads serialized loop_scratch"
    res = dict.fromkeys(keys.split(), 0)
    res["region_loops"] = len(region)
    queue = []  # DS events, oldest first: True for an LDS read
    issued = 0  # deep-loop LDS reads since the last wait that retired one
    for loop, op, operands in insns:
        inside = loop in region
        if op == "tensor_load_to_lds":
            res["tdm_loads_all"] += 1
            res["tdm_loads"] += inside
        elif op.startswith("scratch_"):
            res["loop_scratch"] += inside
        elif op.startswith("ds_"):
            queue.append(bool(_LDS_READ_RE.match(op)))
            if inside and queue[-1]:
                res["lds_reads"] += 1
                issued += 1
        keep = _wait_keep(op, operands, "dscnt")
        if keep is None:
            continue
        before = sum(queue)
        retired = sum(_retire(queue, keep))
        if inside and retired:
            # Every read in flight was issued since the last such wait, and all retire.
            if before == issued == retired <= serial_group:
                res["serialized"] += retired
            issued = 0
    return res


def kernel_metrics(
    asm: str,
    symbol: str,
    min_loop_stores: int = MIN_LOOP_STORES,
    serial_group: int = SERIAL_GROUP,
) -> tuple[dict | None, dict | None]:
    """(METRICS dict, {metric: offending lines}) for `symbol`, or (None, None) if absent.

    A metric the asm does not report (e.g. no resource comments) is None.
    """
    loops = analyze(asm, symbol)
    if loops is None:
        return None, None
    tdm = analyze_tdm_deep_loop(asm, symbol, serial_group)
    store_loops = {
        k: v for k, v in loops["per_loop"].items() if v[0] >= min_loop_stores
    }
    metrics = dict.fromkeys(METRICS)
    metrics.update({k: loops["counts"][k] for k in _MEM_METRICS})
    metrics.update(
        loops=loops["loops"],
        loop_store_drain_waits=len(loops["stall_waits"]),
        store_loops=len(store_loops),
        store_loop_max_vmem_loads=max(
            (n for _, n in store_loops.values()), default=None
        ),
        tdm_loads=tdm["tdm_loads_all"],
        tdm_loop_loops=tdm["region_loops"],
        tdm_loop_tdm_loads=tdm["tdm_loads"],
        tdm_loop_lds_reads=tdm["lds_reads"],
        tdm_loop_lds_serialized=tdm["serialized"],
        tdm_loop_scratch=tdm["loop_scratch"],
        calls=len(loops["calls"]),
    )
    metrics.update(_resources(asm, symbol))
    metrics["vgpr_spill"], metrics["sgpr_spill"] = _spills(asm, symbol) or (None, None)
    evidence = {
        "loop_vmem_loads": loops["loop_loads"],
        "loop_store_drain_waits": loops["stall_waits"],
        "calls": loops["calls"],
        "store_loop_max_vmem_loads": [
            f"{k}: {s} stores, {n} loads" for k, (s, n) in store_loops.items()
        ],
    }
    return metrics, evidence
