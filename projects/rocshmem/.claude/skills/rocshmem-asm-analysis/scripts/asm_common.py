"""Shared helpers for the rocshmem-asm-analysis skill's scripts."""

import re
import shutil
import subprocess


def demangle_all(names):
    """Batch-demangle via a single c++filt invocation.

    Returns {name: demangled}, falling back to the raw name for every
    entry if c++filt isn't available or fails.
    """
    names = list(names)
    if not names or shutil.which("c++filt") is None:
        return {n: n for n in names}
    try:
        proc = subprocess.run(
            ["c++filt"],
            input="\n".join(names),
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        return {n: n for n in names}
    demangled = proc.stdout.splitlines()
    if len(demangled) != len(names):
        return {n: n for n in names}
    return dict(zip(names, demangled))


def template_base_name(demangled):
    """Strip template argument lists and parameter lists from a demangled
    name, leaving a stable "logical function" key to group instantiations
    under (e.g. "rocshmem::rocshmem_put<float>(...)" -> "rocshmem::rocshmem_put").

    Angle brackets and parens are stripped by depth-tracking rather than a
    single regex, since template args themselves nest arbitrarily
    (e.g. "put<Wrapper<int>>").
    """
    out = []
    depth_angle = 0
    depth_paren = 0
    for ch in demangled:
        if ch == "<":
            depth_angle += 1
            continue
        if ch == ">":
            if depth_angle > 0:
                depth_angle -= 1
            continue
        if depth_angle > 0:
            continue
        if ch == "(":
            depth_paren += 1
            continue
        if depth_paren > 0:
            if ch == ")":
                depth_paren -= 1
            continue
        out.append(ch)
    return "".join(out).strip()


# ---------------------------------------------------------------------------
# Linked-disassembly parsing, shared between resolve_disasm_calls.py (one
# named function's real out-of-line calls) and inline_census.py (a
# whole-object sweep of every function's calls). AMDGPU has no direct
# PC-relative call opcode -- every real out-of-line call in a final linked
# (non-relocatable) code object is this s_getpc_b64 / s_add_u32 / s_addc_u32
# / s_swappc_b64 idiom, and llvm-objdump does not annotate the resolved
# target itself since the addend is split across two plain arithmetic
# immediates, not a relocation entry.
# ---------------------------------------------------------------------------

LABEL_RE = re.compile(r"^([0-9a-f]{8,16}) <(.+)>:$")
INSN_RE = re.compile(r"^\s*(\S.*?)\s*//\s*[0-9A-Fa-f]+:\s*[0-9A-Fa-f]+(?:\s+[0-9A-Fa-f]+)?\s*$")
GETPC_RE = re.compile(r"^s_getpc_b64\s+s\[(\d+):(\d+)\]$")
ADD_RE = re.compile(r"^s_add_u32\s+s(\d+),\s*s(\d+),\s*(?:lit\()?(0x[0-9a-fA-F]+|-?\d+)\)?$")
ADDC_RE = re.compile(r"^s_addc_u32\s+s(\d+),\s*s(\d+),\s*(?:lit\()?(0x[0-9a-fA-F]+|-?\d+)\)?$")
SWAPPC_RE = re.compile(r"^s_swappc_b64\s+s\[30:31\],\s*s\[(\d+):(\d+)\]$")
ADDR_RE = re.compile(r"//\s*([0-9A-Fa-f]+):")


def sign_extend(value, bits):
    mask = 1 << (bits - 1)
    return (value ^ mask) - mask


def to_int(tok):
    return int(tok, 16) if tok.startswith("0x") or tok.startswith("-0x") else int(tok)


def parse_symtab(path):
    """Return a sorted list of (start_addr, size, raw_name) from `llvm-objdump -t`.

    Column layout is `<addr> <bind> <type> <section> <size> <name>` but the
    bind/type flag field is variably-spaced (e.g. "l     F", "g     O",
    "l    d "), so it cannot be indexed positionally -- instead, locate the
    section token (the first token starting with '.') and read size/name
    relative to it.
    """
    entries = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            addr_tok = parts[0]
            if not re.fullmatch(r"[0-9A-Fa-f]{8,16}", addr_tok):
                continue
            sec_idx = next((i for i, p in enumerate(parts[1:4], 1) if p.startswith(".")), None)
            if sec_idx is None or "F" not in parts[1:sec_idx]:
                continue
            try:
                addr = int(addr_tok, 16)
                size = int(parts[sec_idx + 1], 16)
            except (ValueError, IndexError):
                continue
            name = " ".join(parts[sec_idx + 2:])
            if not name:
                continue
            entries.append((addr, size, name))
    entries.sort(key=lambda e: e[0])
    return entries


def resolve_addr(symtab, target):
    """Binary-search symtab (sorted by start addr) for the entry containing target."""
    lo, hi, best = 0, len(symtab), None
    while lo < hi:
        mid = (lo + hi) // 2
        if symtab[mid][0] <= target:
            best = symtab[mid]
            lo = mid + 1
        else:
            hi = mid
    if best is None:
        return None
    addr, size, name = best
    if size and target >= addr + size:
        return None
    return name


def iter_functions(disasm_path):
    """Yield (raw_label, [(addr:int, insn:str), ...]) per function block."""
    label, body = None, []
    with open(disasm_path) as f:
        for line in f:
            line = line.rstrip("\n")
            m = LABEL_RE.match(line)
            if m:
                if label is not None:
                    yield label, body
                label, body = m.group(2), []
                continue
            if label is None:
                continue
            am = ADDR_RE.search(line)
            im = INSN_RE.match(line)
            if am and im:
                body.append((int(am.group(1), 16), im.group(1).strip()))
    if label is not None:
        yield label, body


DST_OPERAND_RE = re.compile(r"^\S+\s+s(?:\[(\d+):(\d+)\]|(\d+))\s*(?:,|$)")


def _written_sgprs(insn):
    """SGPR numbers named by the first operand of insn (its destination for
    the scalar ops that matter here, e.g. s_mov_b64 / s_load_* /
    v_readfirstlane_b32). Over-approximates (a few ops put a source first),
    which only ever leaves a call unresolved, never fabricates one."""
    m = DST_OPERAND_RE.match(insn)
    if not m:
        return ()
    if m.group(3) is not None:
        return (int(m.group(3)),)
    return range(int(m.group(1)), int(m.group(2)) + 1)


def find_calls(body):
    """Resolve every s_swappc_b64 in this instruction list to a target address.

    Tracks the PC-relative target per base register pair as (getpc, add,
    addc) instructions are seen, in program order, then matches each swappc
    against whichever pair it reads. Tracked state is dropped as soon as one
    of its registers is overwritten by any other instruction, and after the
    swappc that consumes it, so a later call through the same registers
    without a fresh getpc/add/addc sequence stays unresolved (target None)
    instead of reusing a stale callee. Returns [(addr, target_or_None), ...].
    """
    pending = {}  # (lo_reg, hi_reg) -> pc-after-getpc base address
    calls = []
    lo_val = {}
    hi_val = {}

    def invalidate(regs):
        for r in regs:
            lo_val.pop(r, None)
            hi_val.pop(r, None)
            for key in [k for k in pending if r in k]:
                del pending[key]

    for addr, insn in body:
        m = GETPC_RE.match(insn)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            invalidate((lo, hi))
            pending[(lo, hi)] = addr + 4  # s_getpc_b64 returns addr-of-next-insn
            continue
        m = ADD_RE.match(insn)
        if m:
            dst, src, imm = int(m.group(1)), int(m.group(2)), to_int(m.group(3))
            if dst == src:
                lo_val[dst] = imm & 0xFFFFFFFF
            else:
                invalidate((dst,))
            continue
        m = ADDC_RE.match(insn)
        if m:
            dst, src, imm = int(m.group(1)), int(m.group(2)), to_int(m.group(3))
            if dst == src:
                hi_val[dst] = imm & 0xFFFFFFFF
            else:
                invalidate((dst,))
            continue
        m = SWAPPC_RE.match(insn)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            base = pending.get((lo, hi))
            target = None
            if base is not None and lo in lo_val and hi in hi_val:
                imm64 = (hi_val[hi] << 32) | lo_val[lo]
                target = base + sign_extend(imm64, 64)
            calls.append((addr, target))
            invalidate((lo, hi))
            continue
        invalidate(_written_sgprs(insn))
    return calls
