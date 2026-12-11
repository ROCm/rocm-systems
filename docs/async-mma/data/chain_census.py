#!/usr/bin/env python3
"""Which instructions consume MFMA/WMMA results inside straight-line blocks, and could they be
chained onto the helper that produced the result instead of forcing the issuer to join?

usage: chain_census.py <out.json> <asm files...>
Accepts llvm-objdump -d --no-show-raw-insn output (branch targets as <func+0xoff>) and plain
assembler (.LBBx_y labels; HipKittens-style `.long ... ; mnemonic operands` comments).

Per block (split at labels/branch targets and after branches) we track:
  pending  : registers written by a matrix instruction or by a chainable VALU derived from one
  consumer : a non-matrix instruction reading a pending register (today: helper join)
  chainable: consumer is VALU that writes only VGPRs (no SGPR/VCC/EXEC/memory/cross-lane)
  m-v-m    : a matrix instruction reading a register derived by VALU from a matrix result
Results are tracked only within a block; consumers in a later block are not counted.
"""
import json, re, sys, collections

MATRIX = re.compile(r'^v_(mfma|smfmac|wmma|swmmac)')
NO_DST = re.compile(r'^(global_store|buffer_store|ds_write|ds_store|scratch_store|flat_store|'
                    r'tensor_|s_|v_cmp|v_readlane|v_readfirstlane|global_atomic|buffer_atomic|'
                    r'ds_add|ds_min|ds_max|ds_and|ds_or|ds_xor|exp|image_store|v_nop)')
SGPR_DST = re.compile(r'^(v_cmp|v_readlane|v_readfirstlane|v_cndmask.*_e64$)')
CROSS_LANE = re.compile(r'^(v_permlane|v_readlane|v_writelane|v_readfirstlane|ds_bpermute|ds_permute|'
                        r'ds_swizzle|v_mov_b32_dpp|.*_dpp)')
BRANCH = re.compile(r'^s_(cbranch|branch|setpc|swappc|endpgm|call)')
REG = re.compile(r'\b([vas])\[(\d+):(\d+)\]|\b([vas])(\d+)\b')

def regs(text):
    out = []
    for m in REG.finditer(text):
        if m.group(1):
            k, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
        else:
            k, lo = m.group(4), int(m.group(5)); hi = lo
        out += [(k, r) for r in range(lo, hi + 1)]
    return out

def split_ops(ops):
    parts, depth, cur = [], 0, ''
    for ch in ops:
        if ch == '[': depth += 1
        if ch == ']': depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur.strip()); cur = ''
        else:
            cur += ch
    if cur.strip(): parts.append(cur.strip())
    return parts

def category(m):
    if m.startswith(('global_store', 'buffer_store', 'scratch_store', 'flat_store')): return 'mem-store'
    if m.startswith(('ds_write', 'ds_store')): return 'lds-store'
    if m.startswith('ds_'): return 'lds-other'
    if m.startswith(('v_cvt', 'v_pk_cvt')) or 'cvt' in m: return 'convert/pack'
    if m.startswith(('v_accvgpr', 'v_mov')): return 'move'
    if CROSS_LANE.match(m): return 'cross-lane'
    if m.startswith(('v_exp', 'v_log', 'v_rcp', 'v_rsq', 'v_sqrt', 'v_sin', 'v_cos')): return 'transcendental'
    if m.startswith(('v_max', 'v_min', 'v_pk_max', 'v_pk_min', 'v_med3')): return 'max/min'
    if m.startswith(('v_fma', 'v_pk_fma', 'v_mul', 'v_pk_mul', 'v_add', 'v_pk_add', 'v_sub', 'v_mac',
                     'v_fmac', 'v_dot', 'v_ldexp')): return 'fp/int arith'
    if m.startswith('v_cmp') or m.startswith('v_cndmask'): return 'compare/select'
    if m.startswith(('v_and', 'v_or', 'v_xor', 'v_lshl', 'v_lshr', 'v_ashr', 'v_bfe', 'v_bfi',
                     'v_perm', 'v_alignbit', 'v_not')): return 'bitwise'
    if m.startswith('v_'): return 'other-valu'
    return 'other'

def norm(m):
    return re.sub(r'_e(32|64)$', '', m)

def parse(path):
    """Yield functions as lists of (addr, mnem, ops, target) with block leaders resolved."""
    funcs, cur, base, labels = [], None, 0, {}
    idx = 0
    for line in open(path, errors='replace'):
        h = re.match(r'^([0-9a-f]{8,16}) <(.+)>:', line)
        if h:
            # Tensile exports every branch label as a symbol; keep those inside the current kernel.
            if cur is None or not h.group(2).startswith('label_'):
                cur = {'name': h.group(2), 'insns': [], 'labels': set()}; funcs.append(cur)
                base = int(h.group(1), 16)
            cur['labels'].add(len(cur['insns'])); labels[h.group(2)] = (id(cur), len(cur['insns']))
            continue
        lab = re.match(r'^([.\w$]+):', line)
        if lab and not line.startswith('\t'):
            if cur is None:
                cur = {'name': path, 'insns': [], 'labels': set()}; funcs.append(cur)
            cur['labels'].add(len(cur['insns'])); labels[lab.group(1)] = (id(cur), len(cur['insns'])); continue
        if not line.startswith(('\t', ' ')): continue
        text = line.strip()
        if text.startswith('.long') and ';' in text:
            text = text.split(';', 1)[1].strip()
        if not text or text.startswith(('.', ';', '//')): continue
        addr = None; target = None
        if '//' in text:
            code, cmt = text.split('//', 1)
            a = re.match(r'\s*([0-9A-Fa-f]+):', cmt)
            if a: addr = int(a.group(1), 16)
            t = re.search(r'<[^>+]+\+0x([0-9a-f]+)>', cmt)
            if t: target = ('addr', base + int(t.group(1), 16))
            text = code.strip()
        # gfx1250 VGPR MSB mode: objdump prints the encoded register and the real one in a comment.
        text = re.sub(r'([vas]\[?[\d:]+\]?)\s*/\*\s*([vas]\[?[\d:]+\]?)\s*\*/', r'\2', text)
        mn = text.split()[0]
        if not re.match(r'^[a-z_][a-z0-9_]*$', mn): continue
        ops = text[len(mn):].strip()
        if BRANCH.match(mn) and target is None:
            tl = re.match(r'([.\w$]+)', ops)
            if tl and not tl.group(1).isdigit(): target = ('label', tl.group(1))
        if cur is None:
            cur = {'name': path, 'insns': [], 'labels': set()}; funcs.append(cur)
        cur['insns'].append([addr if addr is not None else idx, mn, ops, target]); idx += 1
    # resolve targets to instruction indices
    for f in funcs:
        pos = {ins[0]: i for i, ins in enumerate(f['insns'])}
        f['targets'] = []
        for i, ins in enumerate(f['insns']):
            t = ins[3]
            if not t: continue
            if t[0] == 'addr' and t[1] in pos: f['targets'].append((i, pos[t[1]]))
            if t[0] == 'label' and t[1] in labels and labels[t[1]][0] == id(f):
                f['targets'].append((i, labels[t[1]][1]))
    return funcs

def analyze(funcs, acc):
    for f in funcs:
        ins = f['insns']; n = len(ins)
        if not any(MATRIX.match(x[1]) for x in ins): continue
        leaders = {0} | set(f['labels'])
        for i, (src, dst) in enumerate(f['targets']):
            leaders.add(dst)
        for i, x in enumerate(ins):
            if BRANCH.match(x[1]) and i + 1 < n: leaders.add(i + 1)
        in_loop = [False] * n
        back = [(t, b) for b, t in f['targets'] if t <= b]
        for t, b in back:
            if any(t <= t2 and b2 <= b and (t2, b2) != (t, b) for t2, b2 in back):
                continue  # not innermost
            for k in range(t, b + 1): in_loop[k] = True
        order = sorted(leaders)
        for bi, start in enumerate(order):
            end = order[bi + 1] if bi + 1 < len(order) else n
            pending = {}  # reg -> (kind, producer index, depth)
            for i in range(start, end):
                _, mn, ops, _ = ins[i]
                loop = 'loop' if in_loop[i] else 'other'
                parts = split_ops(ops)
                has_dst = not NO_DST.match(mn) and parts and regs(parts[0])
                dst = regs(parts[0]) if has_dst else []
                src = [r for p in (parts[1:] if has_dst else parts) for r in regs(p)]
                if MATRIX.match(mn):
                    acc['matrix'][loop] += 1
                    srcs = set(src) | (set(dst) if mn.startswith(('v_swmmac', 'v_smfmac')) else set())
                    derived = [pending[r] for r in srcs if r in pending and pending[r][0] == 'derived']
                    if derived:
                        acc['mvm'][loop] += 1
                        acc['mvm_ops'][norm(mn)] += 1
                    for r in dst:
                        pending[r] = ('mma', i, 0)
                    continue
                hits = [pending[r] for r in set(src) if r in pending]
                if hits:
                    cat = category(mn)
                    chainable = (mn.startswith('v_') and not SGPR_DST.match(mn) and not CROSS_LANE.match(mn)
                                 and 'vcc' not in ops.split(',')[0] and 'exec' not in ops)
                    depth = max(h[2] for h in hits) + 1
                    dist = i - max(h[1] for h in hits)
                    acc['consumers'][loop] += 1
                    acc['by_op'][loop][norm(mn)] += 1
                    acc['by_cat'][loop][cat] += 1
                    acc['chainable'][loop] += chainable
                    acc['dist'][loop].append(dist)
                    acc['depth_max'] = max(acc['depth_max'], depth)
                    for r in dst:
                        if chainable: pending[r] = ('derived', i, depth)
                        else: pending.pop(r, None)
                else:
                    for r in dst: pending.pop(r, None)
                    acc['other'][loop] += 1

def new_acc():
    return {'matrix': collections.Counter(), 'consumers': collections.Counter(),
            'chainable': collections.Counter(), 'other': collections.Counter(),
            'mvm': collections.Counter(), 'mvm_ops': collections.Counter(),
            'by_op': collections.defaultdict(collections.Counter),
            'by_cat': collections.defaultdict(collections.Counter),
            'dist': collections.defaultdict(list), 'depth_max': 0}

def family(path):
    base = path.split('/')[-1]
    m = re.match(r'^\d+_([a-z0-9_]+?)(?:_gfx1250)?__', base)
    return m.group(1) if m else base.rsplit('.', 1)[0]

if __name__ == '__main__':
    out, files = sys.argv[1], sys.argv[2:]
    fams = collections.defaultdict(new_acc)
    for p in files:
        analyze(parse(p), fams[family(p)])
    res = {}
    for k, a in fams.items():
        d = {}
        for key in ('matrix', 'consumers', 'chainable', 'other', 'mvm'):
            d[key] = dict(a[key])
        d['mvm_ops'] = dict(a['mvm_ops'].most_common(8))
        d['by_op'] = {l: dict(c.most_common(12)) for l, c in a['by_op'].items()}
        d['by_cat'] = {l: dict(c.most_common()) for l, c in a['by_cat'].items()}
        d['dist_median'] = {l: sorted(v)[len(v) // 2] for l, v in a['dist'].items() if v}
        d['depth_max'] = a['depth_max']
        res[k] = d
    json.dump(res, open(out, 'w'), indent=1)
