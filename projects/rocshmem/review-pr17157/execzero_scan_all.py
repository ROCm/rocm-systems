#!/usr/bin/env python3
"""Scan a disassembled AMDGPU code object for per-lane vector instructions placed where exec
is provably 0 (fall-through of a divergent loop exit, before the next exec write).
Excludes exec-independent ops (v_writelane/v_readlane/v_readfirstlane, cache wb/inv)."""
import re, sys, subprocess
SAFE = re.compile(r'^(v_writelane|v_readlane|v_readfirstlane|global_wb|global_inv|buffer_gl|global_wbinv|v_nop)')
cur=None; funcs={}; order=[]
for l in open(sys.argv[1]):
    m=re.match(r'^[0-9a-f]+ <(.+)>:', l)
    if m: cur=m.group(1); funcs[cur]=[]; order.append(cur); continue
    if cur and l.startswith('\t'): funcs[cur].append(l.split('//')[0].strip())
tot=0
for f in order:
    ins=funcs[f]; sites=[]
    for i,s in enumerate(ins):
        m=re.match(r's_cbranch_execnz (\d+)', s)
        if not m or int(m.group(1))<32768: continue
        if not (i and re.match(r's_and_not1_b32 exec_lo, exec_lo, s\d+', ins[i-1])): continue
        bad=[]
        for j in range(i+1,min(i+60,len(ins))):
            t=ins[j]; op=t.split()[0] if t else ''
            if op.startswith('s_') and len(t.split())>1 and (t.split()[1].startswith('exec') or 'saveexec' in op): break
            if op.startswith(('s_branch','s_cbranch','s_setpc')): break
            if SAFE.match(op): continue
            if op.startswith('v_') or op.split('_')[0] in ('flat','global','buffer','scratch','ds'): bad.append(t)
        if bad: sites.append(bad)
    if sites:
        tot+=len(sites)
        dem=subprocess.run(['c++filt',f],capture_output=True,text=True).stdout.strip()
        print("%2d  %s" % (len(sites), dem[:140]))
        if len(sys.argv)>2:
            for b in sites: print("      ", " | ".join(b))
print("TOTAL sites:", tot)
