"""Static instruction counts for one function of an AMDGPU .s file (clang -S).

kernel_metrics() returns the standard metric dict (METRICS) that the golden files
check. It is built from analyze() (loops, memory operations, store-draining waits),
analyze_tdm_deep_loop() (LDS reads of the TDM deep loop) and the compiler's resource
comments and metadata. The asm is walked in text order with LLVM's verbose-asm loop
comments; counts are per instruction in the text, not per executed instruction.
"""

from __future__ import annotations

import collections
import fnmatch
import re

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
    "store_loops": f"loops with >= {MIN_LOOP_STORES} vector stores of their own",
    "store_loop_max_vmem_loads": "most vector loads in one store loop (None without a store loop)",
    "tdm_loads": "tensor_load_to_lds",
    "tdm_loop_loops": "loops in the TDM deep loop (0 without a TDM path)",
    "tdm_loop_tdm_loads": "tensor_load_to_lds in the TDM deep loop",
    "tdm_loop_lds_reads": "LDS reads in the TDM deep loop",
    "tdm_loop_lds_serialized": f"of those, reads issued and drained in groups <= {SERIAL_GROUP}",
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


def function_name(symbol):
    """The name of a plain C++ function from its Itanium symbol, else the symbol."""
    m = _MANGLED_RE.match(symbol)
    if m:
        start = m.end()
        return symbol[start : start + int(m.group(1))]
    return symbol


def find_functions(asm, pattern):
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
    """Parse the loop comments of a function body.

    Returns [(innermost loop or None, op, operands)] per instruction,
    {loop: parent loop or None}, and per loop header, in text order, the index
    of the first instruction after its label.
    """
    insns, parent, parents, headers = [], {}, [], []
    loop = block = None
    for line in body:
        label = _LABEL_RE.match(line)
        if label:
            block, loop, parents = label.group(1), None, []
        elif not _COMMENT_RE.match(line):
            m = _INSN_RE.match(line)
            if m:
                insns.append((loop, m.group(1), m.group(2).strip()))
            continue
        # The block's label line and the comment lines that follow it.
        mp = _PARENT_RE.search(line)
        if mp:
            parents.append(mp.group(1))
        mi = _IN_LOOP_RE.search(line)
        if _HEADER_RE.search(line) and block:
            loop = block
            parent[block] = parents[-1] if parents else None
            headers.append(len(insns))
        elif mi:
            loop = mi.group(1)
    return insns, parent, headers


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


def analyze(asm, symbol):
    """Count what `symbol` and its loops do, or return None if it is absent.

    Walks the asm in text order. At each loop header the previous iteration's
    stores are assumed in flight (they arrive over the back edge). gfx9 retires
    loads and stores through one counter (vmcnt), in issue order, so a wait for a
    load also drains a store issued before it; gfx12 has separate load and store
    counters, and both are checked.

    Returns a dict:
      loops        loop headers
      loop_stores  vector stores inside loops
      loop_loads   vector loads inside loops (lines)
      stall_waits  waits inside loops that hold back the stores (lines): on
                   gfx9 an s_waitcnt vmcnt(N) that retires a store, on gfx12 an
                   s_wait_storecnt* that retires a store or an s_wait_loadcnt*
                   that retires a load issued inside a loop
      calls        call instructions (lines); the counts need full inlining
      per_loop     {innermost loop: [vector stores, vector loads]}
      counts       {"<vmem|smem|lds>_<loads|stores>" and "loop_" ones: count}
    """
    body = _function_body(asm, symbol)
    if body is None:
        return None
    insns, _, headers = _loop_instructions(body)
    res = {
        "loops": len(headers),
        "loop_stores": 0,
        "loop_loads": [],
        "stall_waits": [],
        "calls": [],
        "per_loop": collections.defaultdict(lambda: [0, 0]),
        "counts": collections.Counter(),
    }
    back_edges = collections.Counter(headers)
    vm_queue = []  # gfx9 vmcnt events, oldest first: True for a store
    load_queue = []  # gfx12 loadcnt events, oldest first: True if in a loop
    store_queue = []  # gfx12 storecnt events
    for i, (loop, op, operands) in enumerate(insns):
        vm_queue += [True] * back_edges[i]
        store_queue += [True] * back_edges[i]
        in_loop = loop is not None
        text = f"{op} {operands}".rstrip()
        if _CALL_RE.match(op):
            res["calls"].append(text)
        mem = _mem_class(op, operands)
        if mem:
            res["counts"][f"{mem[0]}_{mem[1]}s"] += 1
            res["counts"][f"loop_{mem[0]}_{mem[1]}s"] += in_loop
        kind = mem[1] if mem and mem[0] == "vmem" else None
        if kind == "store":
            vm_queue.append(True)
            store_queue.append(True)
            if in_loop:
                res["loop_stores"] += 1
                res["per_loop"][loop][0] += 1
        elif kind == "load":
            vm_queue.append(False)
            load_queue.append(in_loop)
            if in_loop:
                res["loop_loads"].append(text)
                res["per_loop"][loop][1] += 1
        elif op == "s_waitcnt":
            mv = _VMCNT_RE.search(operands)
            if mv and any(_retire(vm_queue, int(mv.group(1)))) and in_loop:
                res["stall_waits"].append(text)
        else:
            keep = _wait_keep(op, operands, "loadcnt")
            stall = keep is not None and any(_retire(load_queue, keep))
            keep = _wait_keep(op, operands, "storecnt")
            stall |= keep is not None and any(_retire(store_queue, keep))
            if stall and in_loop:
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
        m = re.compile(r"^; %s: (\d+)" % name, re.M).search(asm, max(end, 0))
        if m and end >= 0:
            res[key] = int(m.group(1))
    return res


def _spills(asm, symbol):
    """(VGPR, SGPR) spill counts from the amdhsa metadata of `symbol`, or None."""
    for entry in asm.split("\n  - "):
        if re.search(r"^\s*\.name:\s+%s$" % re.escape(symbol), entry, re.M):
            pat = r"\.%s_spill_count:\s+(\d+)"
            counts = [re.search(pat % k, entry) for k in ("vgpr", "sgpr")]
            return tuple(int(m.group(1)) if m else None for m in counts)
    return None


def _loop_nest(parent, root):
    nest = {root}
    while True:
        more = {c for c, p in parent.items() if p in nest} - nest
        if not more:
            return nest
        nest |= more


def analyze_tdm_deep_loop(asm, symbol):
    """Measure the TDM deep loop of `symbol`, or return None if it is absent.

    reduceDeep() with EnableTma stages each peer tile into LDS with
    tensor_load_to_lds, then every lane reads it back with ds_load. The deep loop
    is every loop that reads LDS and has a tensor_load_to_lds in its loop nest,
    with its child loops. The asm is walked in text order and DS events retire in
    issue order, as in analyze(). Returns a dict:
      region_loops    loops in the deep loop (0 when the TDM path is absent)
      tdm_loads       tensor_load_to_lds in the deep loop (_all: in the kernel)
      lds_reads       LDS reads in the deep loop
      dscnt_waits     waits on dscnt in the deep loop
      drain_waits     of those, waits for dscnt 0 that retire an LDS read
      serialized      LDS reads issued in groups of <= SERIAL_GROUP, each group
                      waited for before the next read is issued
      in_flight       mean LDS reads outstanding at the waits that retire one
      loop_scratch    scratch (spill) accesses in the deep loop
      vgpr, sgpr, occupancy, scratch (bytes) of the kernel
    """
    body = _function_body(asm, symbol)
    if body is None:
        return None
    insns, parent, _ = _loop_instructions(body)
    reads_lds = {loop for loop, op, _ in insns if loop and _LDS_READ_RE.match(op)}
    has_tdm = {loop for loop, op, _ in insns if loop and op == "tensor_load_to_lds"}
    region = set()
    for loop in reads_lds:
        nest = _loop_nest(parent, loop)
        if nest & has_tdm:
            region |= nest
    keys = "tdm_loads tdm_loads_all lds_reads dscnt_waits drain_waits serialized"
    res = dict.fromkeys(keys.split() + ["loop_scratch"], 0)
    res["region_loops"] = len(region)
    queue = []  # DS events, oldest first: True for an LDS read
    issued = 0  # deep-loop LDS reads since the last wait that retired one
    in_flight = []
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
        res["dscnt_waits"] += inside
        if inside and retired:
            in_flight.append(before)
            res["drain_waits"] += keep == 0
            # Every read in flight was issued since the last such wait, and all retire.
            if before == issued == retired <= SERIAL_GROUP:
                res["serialized"] += retired
            issued = 0
    res["in_flight"] = sum(in_flight) / len(in_flight) if in_flight else 0.0
    res.update(_resources(asm, symbol))
    return res


def kernel_metrics(asm, symbol):
    """(METRICS dict, {metric: offending lines}) for `symbol`, or (None, None) if absent.

    A metric the asm does not report (e.g. no resource comments) is None.
    """
    r = analyze(asm, symbol)
    if r is None:
        return None, None
    tdm = analyze_tdm_deep_loop(asm, symbol)
    store_loops = {k: v for k, v in r["per_loop"].items() if v[0] >= MIN_LOOP_STORES}
    m = dict.fromkeys(METRICS)
    m.update({k: r["counts"][k] for k in _MEM_METRICS})
    m.update(
        loops=r["loops"],
        loop_store_drain_waits=len(r["stall_waits"]),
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
        calls=len(r["calls"]),
    )
    m.update(_resources(asm, symbol))
    m["vgpr_spill"], m["sgpr_spill"] = _spills(asm, symbol) or (None, None)
    evidence = {
        "loop_vmem_loads": r["loop_loads"],
        "loop_store_drain_waits": r["stall_waits"],
        "calls": r["calls"],
        "store_loop_max_vmem_loads": [
            f"{k}: {s} stores, {n} loads" for k, (s, n) in store_loops.items()
        ],
    }
    return m, evidence
