#!/usr/bin/env python3
"""Parse AMDGPU .s `.set F.num_vgpr, max(own, callee.num_vgpr, ...)` lines and print, per kernel,
the chain of functions that sets its peak VGPR (and private segment size).
usage: calltree.py FILE.s KERNEL_REGEX [--depth N]"""
import re, sys, subprocess, functools
path, kre = sys.argv[1], re.compile(sys.argv[2])
depth = int(sys.argv[sys.argv.index('--depth')+1]) if '--depth' in sys.argv else 6
vg, ps, flags = {}, {}, {}
setre = re.compile(r'^\s*\.set\s+(\S+?)\.(num_vgpr|private_seg_size|has_recursion|has_dyn_sized_stack|has_indirect_call),\s*(.*)$')
for line in open(path, errors='replace'):
    if '.set' not in line: continue
    m = setre.match(line)
    if not m: continue
    f, k, expr = m.groups()
    if k == 'num_vgpr': vg[f] = expr
    elif k == 'private_seg_size': ps[f] = expr
    else: flags.setdefault(f, {})[k] = expr
def parse_max(expr, suffix):
    expr = expr.strip()
    own = None; callees = []
    inner = expr[4:-1] if expr.startswith('max(') else expr
    for tok in [t.strip() for t in inner.split(',')]:
        if tok.endswith(suffix): callees.append(tok[:-len(suffix)])
        else:
            try: own = int(tok) if own is None else max(own, int(tok))
            except ValueError: pass
    return own or 0, callees
@functools.lru_cache(None)
def total(f):
    if f not in vg: return 0
    own, cs = parse_max(vg[f], '.num_vgpr')
    return max([own] + [total(c) for c in cs if c != f])
_dm = {}
def dem(names):
    names=[n for n in names if n not in _dm]
    if names:
        out = subprocess.run(['c++filt'], input='\n'.join(n[2:] if n.startswith('.L') else n for n in names), capture_output=True, text=True).stdout.split('\n')
        for n,o in zip(names,out): _dm[n]=o
def show(f, d, seen):
    own, cs = parse_max(vg.get(f,'0'), '.num_vgpr')
    dem([f]+cs)
    fl = flags.get(f, {})
    rec = ' REC' if fl.get('has_recursion','0') not in ('0',) and fl.get('has_recursion','0') != '0' else ''
    print('  '*d + f'[own {own:3d} tot {total(f):3d}]{rec} {_dm[f][:150]}')
    if d >= depth: return
    for c in sorted(set(cs), key=lambda c: -total(c)):
        if c in seen: continue
        if total(c) < 30 and d>0: continue
        show(c, d+1, seen | {c})
for f in vg:
    dem([f])
    if kre.search(_dm[f]) or kre.search(f):
        print('='*100); show(f, 0, {f})
