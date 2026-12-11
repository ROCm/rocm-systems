#!/usr/bin/env python3
"""walls.py <kinds.json> <asm files...>
For each file: find backward-branch loops containing matrix instructions (innermost), classify every
instruction in those loop bodies against the async-MMA plan gates (safe_inline / Ordinary wall / Alu),
and print the mnemonics that END a block or act as hoist WALLS, with counts."""
import sys, re, json, collections, os
kinds = json.load(open(sys.argv[1]))
MATRIX = re.compile(r'^v_(mfma|smfmac|wmma|swmmac)')
LDS_READ = {'ds_read_b32','ds_read_b64','ds_read_b96','ds_read_b128','ds_read2_b32','ds_read2_b64','ds_read2st64_b32',
 'ds_read2st64_b64','ds_read_i8','ds_read_u8','ds_read_i16','ds_read_u16','ds_read_i8_d16','ds_read_i8_d16_hi','ds_read_u8_d16',
 'ds_read_u8_d16_hi','ds_read_u16_d16','ds_read_u16_d16_hi','ds_read_b64_tr_b4','ds_read_b64_tr_b8','ds_read_b64_tr_b16',
 'ds_read_b96_tr_b6','ds_bpermute_b32'}
# gfx1250 spellings
LDS_READ |= {m.replace('ds_read','ds_load') for m in LDS_READ}
WAIT = re.compile(r'^s_wait(cnt|_loadcnt|_dscnt|_kmcnt|_storecnt|_xcnt|_samplecnt|_bvhcnt|_expcnt|_vscnt|_depctr|cnt_)')
BRANCH = re.compile(r'^s_(cbranch|branch|setpc|swappc|endpgm|call|getpc|trap|barrier|sleep|sethalt|rfe)')
NOPS = {'s_nop','v_nop','s_delay_alu','s_setprio'}
def base(mn):
    mn = mn.split('//')[0]
    for suf in ('_e32','_e64','_dpp','_sdwa'):
        if mn.endswith(suf): mn = mn[:-len(suf)]
    return mn
def classify(mn, ops):
    b = base(mn)
    k = kinds.get(b)
    if MATRIX.match(b): return 'MMA'
    if BRANCH.match(b) or b.startswith('v_cmpx') or 'saveexec' in b or re.match(r'^exec', ops): return 'END:control/exec'
    if 'row_' in ops or 'quad_perm' in ops or 'dpp' in mn: return 'END:dpp'
    if b in LDS_READ: return 'WALL:lds read (make transparent)'
    if b.startswith(('ds_write','ds_store')): return 'WALL:lds write (transparent now)'
    if b.startswith('ds_'): return 'END:other ds ' + b
    if WAIT.match(b): return 'END:wait_alu/idle' if b in ('s_wait_alu','s_wait_idle') else 'WALL:waitcnt (make transparent)'
    if k == 'memory': return 'WALL:vmem (stays)'
    if k == 'arith':
        dst = ops.split(',')[0].strip() if ops else ''
        if dst == 'm0': return 'ALU'
        if dst.startswith(('exec','flat_scratch','ttmp','xnack','src_')): return 'END:special dst %s' % b
        m = re.match(r's\[?(\d+)', dst)
        if m and int(m.group(1)) >= 102: return 'END:special sgpr dst'
        return 'ALU'
    return 'END:none-kind %s' % b
def parse(path):
    lines = open(path, errors='replace').read().splitlines()
    insts = []  # (idx, mnemonic, ops, addr)
    labels = {}; syms = {}
    for i, raw in enumerate(lines):
        s = raw.strip()
        m = re.match(r'^([0-9a-f]{8,}) <(\S+)>:', s)
        if m: syms[m.group(2)] = int(m.group(1), 16); labels[m.group(2)] = len(insts); continue
        m = re.match(r'^(\.?[A-Za-z_][\w.$]*):', s)
        if m: labels[m.group(1)] = len(insts); continue
        if not s or s.startswith(('//', ';', '.', '#', '/*')): continue
        s = re.sub(r'^\s*[0-9a-f]+:\s*', '', s)  # objdump address prefix
        addr = None
        m = re.search(r'//\s*([0-9A-Fa-f]{8,}):', s)
        if m: addr = int(m.group(1), 16)
        code = s.split('//')[0].split(';')[0].strip()
        if not code: continue
        parts = code.split(None, 1)
        insts.append((len(insts), parts[0], parts[1] if len(parts) > 1 else '', addr))
    addr_to_idx = {a: i for i, _, _, a in insts if a is not None}
    loops = []
    for i, mn, ops, addr in insts:
        if not mn.startswith(('s_cbranch', 's_branch')): continue
        tgt = ops.strip()
        t = None
        if tgt in labels: t = labels[tgt]
        else:
            m = re.match(r'<(\S+?)\+0x([0-9a-f]+)>', tgt) or re.match(r'<(\S+?)>', tgt)
            if m:
                a = syms.get(m.group(1), 0) + (int(m.group(2), 16) if m.lastindex == 2 else 0)
                t = addr_to_idx.get(a)
        if t is not None and t <= i: loops.append((t, i))
    loops = [l for l in loops if any(MATRIX.match(base(insts[j][1])) for j in range(l[0], l[1] + 1))]
    # innermost: drop loops that strictly contain another matrix loop
    inner = [l for l in loops if not any(o != l and l[0] <= o[0] and o[1] <= l[1] for o in loops)]
    return insts, sorted(set(inner))

REG = re.compile(r'\b(v|a|acc)\[(\d+):(\d+)\]|\b(v|a)(\d+)\b')
def regs(text):
    out=set()
    for m in REG.finditer(text):
        if m.group(1):
            k=m.group(1); lo,hi=int(m.group(2)),int(m.group(3))
        else:
            k=m.group(4); lo=hi=int(m.group(5))
        base = 256 if k in ('a','acc') else 0
        out.update(range(base+lo, base+hi+1))
    return out
def split_ops(ops):
    parts=[];depth=0;cur=''
    for ch in ops:
        if ch=='[': depth+=1
        if ch==']': depth-=1
        if ch==',' and depth==0: parts.append(cur);cur=''
        else: cur+=ch
    if cur.strip(): parts.append(cur)
    return [p.strip() for p in parts]
STORE = re.compile(r'^(ds_write|ds_store|global_store|buffer_store|flat_store|scratch_store|exp|s_)')
for path in sys.argv[2:]:
    insts, loops = parse(path)
    name=os.path.basename(os.path.dirname(path))[:8]+'/'+os.path.basename(path)
    for lo,hi in loops:
        # segment into blocks: a block starts at the first MMA after an END and ends before the next END
        blocks=[];cur=None
        for j in range(lo,hi+1):
            mn,ops=insts[j][1],insts[j][2]; b=base(mn); cl=classify(mn,ops)
            if cl.startswith('END'):
                if cur: blocks.append(cur); cur=None
                continue
            if cur is None:
                if cl!='MMA': continue   # plan starts at a candidate MMA
                cur={'factors':set(),'writes':[],'n':0,'mma':0}
            cur['n']+=1
            parts=split_ops(ops)
            if cl=='MMA':
                cur['mma']+=1
                if len(parts)>=3: cur['factors']|=regs(parts[1])|regs(parts[2])
            # destination = first operand for VALU / loads with a VGPR dst
            if parts and not STORE.match(b) and (b.startswith(('v_','ds_','buffer_load','global_load','flat_load','scratch_load'))):
                dst=regs(parts[0])
                if cl!='MMA' and dst: cur['writes'].append((cur['n'],dst))
        if cur: blocks.append(cur)
        blocks=[bk for bk in blocks if bk['mma']]
        if not blocks: continue
        n=len(blocks); pairs=[]
        for i in range(n):
            s=blocks[(i+1)%n]
            hit=None
            for pos,w in s['writes']:
                if w & blocks[i]['factors']: hit=(pos,len(w & blocks[i]['factors'])); break
            pairs.append(hit)
        print(f"{name}: loop {hi-lo+1} insns, {n} plan blocks/iter, MMAs per block {[b['mma'] for b in blocks]}")
        print(f"   successor factor-overwrite (pos in next block, regs): {pairs}   self-loop={'yes' if n==1 else 'no'}")
