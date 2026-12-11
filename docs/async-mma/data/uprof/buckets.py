#!/usr/bin/env python3
"""Bucket a uProf session's CU-thread CPU time and price the idealization ceilings.

usage: buckets.py <session-dir> [<session-dir> ...] [--tsv out.tsv] [--unk N]

Basis: the emulation (CU) thread, i.e. the thread with the most librocjitsu
samples.  Under a 1-CU / 0-helper config that thread's CPU time is the kernel's
critical path, so a bucket's share f converts directly into a ceiling 1/(1-f)
for "make this bucket free" and 1/max(1-f, f/H) for "move it to H helpers".
"""
import argparse, json, os, re, sys

import duckdb

EV = 'event#0x200000000e000'

# ordered (bucket, regex) - first match wins
RULES = [
    # --- matrix arithmetic, the thing async-MMA offloads --------------------
    ("mma.scale",  r"scalbn|ldexp|__wrap_scalbnf|apply_e8m0|e8m0_scale|scale_block|read_mfma_scale|mfma_scale_e8m0"),
    ("mma.arith",  r"arith::\w+::(mfma|wmma|smfmac|dot)|mfma_|wmma_|smfmac_|exec_dense|matrix_kernel|mixed_kernel"),
    ("mma.issue",  r"Mfma\w*::execute_impl|Wmma\w*::execute_impl|Smfmac\w*::execute_impl|read_matrix_pointers|MmaAdmission|matrix_coexecution|mma_plan|AsyncInstructionWindow|MatrixCoexecution"),
    # --- memory -------------------------------------------------------------
    ("lds",        r"\bDs\w+::execute_impl|execute_lds_access|lds_inline|LdsInline|lds_store_plan|lds_load|write_lds_dst|ds_calculate|DsRead|DsWrite|amdgpu::Lds::"),
    ("vmem",       r"(Flat|Global|Buffer|Mubuf|Mtbuf|Scratch|Tbuffer)\w*::execute_impl|try_direct_vector_access|copy_backing_spans|vector_complete|VectorMemState|CoalescedLane|for_each_\w*lane\w*run|scatter_lane_run|proves_lane_overlap|whole_element_bytes_in_range|LegacyAddressSpace|VmDirect|MemoryPipeline|MemoryIngress|GpuVmAccess|transpose_response|snapshot_vm_access|GpuAlias|Backing|addr_calc|memory_pipeline|route_prepared_memory|owns_memory_result|VmLocalGrant|PageTableCache|PageTable"),
    ("waitcheck",  r"track_memory_wait|MemoryWait|wait_counter|check_instruction_pending|MemoryWaitScoreboard"),
    # --- issue / decode -----------------------------------------------------
    ("issue",      r"issue_instruction|execute_instruction|ComputeUnitCore::step|run_quantum|InstructionCache|DecodedInstructionCache|Decoder::|begin_instruction_execution|end_instruction_execution|select_wave|record_gws|execute_flat_plan|advance_pc|valu_destinations_allocated|RegAllocation|note_lds_inline|workitem_local_coord|DispatchEntry|resolve_scalar_storage_range|dispatch_|update_wf_states|tracks_explicit_source"),
    # --- non-matrix execution ----------------------------------------------
    ("salu",       r"execute_with_backend<rocjitsu::\w+::S\w+|::S\w+Sop\d|SopK|SopP|SopC"),
    ("valu",       r"::execute_impl|arith::|RegisterAccess|VgprRead|raw_vgpr|read_vgpr|write_vgpr|SoftwareLazyRegisterStorage|VectorReg|resolve_src|Operand::|destination_register|simdojo::|execute_with_backend|rj_arith_|packed_arithmetic|scalar_register_for_selector|apply_gpr_idx"),
    ("fenv",       r"fesetenv|feholdexcept|fegetenv|feupdateenv|fesetround|ScopedFenv|fenv_t"),
    ("transcend",  r"util::detail::(exp|log|sin|cos|pow|rcp|rsq|sqrt)::|exp::round_even|exp::evaluate|sfu_|transcendental"),
    # --- host-side overheads -------------------------------------------------
    ("sync",       r"pthread_mutex|pthread_rwlock|ConditionalWakeSpinlock|futex|__lll_lock|sched_yield|HostFutexParking"),
    ("stdlib",     r"^(int )?std::|std::vector<|std::unique_ptr<|std::__atomic_base|_Sp_counted_base|__countr_zero|__memcmp|__bit"),
    ("libc",       r"malloc|_int_free|\bfree\b|_int_malloc|tcache|unlink_chunk|memmove|memcpy|memset|__tls_get_addr|operator new|operator delete"),
]
HOST_MODULES = r"libhsa-runtime|libamdhip|libLLVM|libclang|python3|libtorch|libc10|ld-linux|vdso"
OFFLOADABLE = ("mma.arith", "mma.scale")


def classify(name, module):
    n = name or "UNRESOLVED"
    n = n.replace("[inlined] ", "")
    for b, rx in RULES:
        if re.search(rx, n):
            return b
    if module and re.search(HOST_MODULES, module):
        return "host"
    return "other"


def analyze(session, unk=0):
    db = os.path.join(session, "cpu.db")
    meta = json.load(open(os.path.join(session, "meta.json")))
    con = duckdb.connect(db, read_only=True)
    # The emulation (CU) thread of every profiled process: the thread whose time
    # is overwhelmingly inside librocjitsu.  A case may fork more than one
    # process (repeat loops, warmup launchers); sum their CU threads.
    per = con.execute(f'''select s.processId, s.threadId,
            sum(s."{EV}") tot,
            sum(case when m.path like '%librocjitsu.so' then s."{EV}" else 0 end) rj
        from UnifiedSampleSeries s left join Module m on m.id=s.moduleId
        group by 1,2''').fetchall()
    # Per process, the emulation thread is the one with the most librocjitsu
    # time.  Share alone misfires: on long Triton runs the same thread also
    # carries JIT and libc time and can fall below half.
    best = {}
    for p, t, tot, rj in per:
        if tot <= 20 or rj <= 0.2 * tot:
            continue
        if rj > best.get(p, (0, None))[0]:
            best[p] = (rj, t)
    cu_threads = [(p, t) for p, (rj, t) in best.items()]
    if not cu_threads:
        return None
    tid = cu_threads[0][1]
    keys = ",".join(f"({p},{t})" for p, t in cu_threads)
    rows = con.execute(f'''select f.name, m.path, sum(s."{EV}") v from UnifiedSampleSeries s
        left join Function f on f.id=s.functionId left join Module m on m.id=s.moduleId
        where (s.processId, s.threadId) in ({keys}) group by 1,2''').fetchall()
    proc = con.execute(f'select sum(s."{EV}") from UnifiedSampleSeries s').fetchone()[0]
    tot = sum(r[2] for r in rows)
    agg, unknown = {}, []
    for name, mod, v in rows:
        b = classify(name, mod)
        agg[b] = agg.get(b, 0.0) + v
        if b == "other":
            unknown.append((v, (name or "UNRESOLVED"), (mod or "").split("/")[-1]))
    unknown.sort(reverse=True)
    out = {"case": meta["case"], "role": meta.get("role"), "arch": meta.get("arch"),
           "t_s": meta.get("t_s"), "valid": meta.get("valid"),
           "cu_tid": tid, "cu_samples": tot, "proc_samples": proc,
           "cu_share_of_proc": tot / proc if proc else None,
           "buckets": {k: v / tot for k, v in sorted(agg.items(), key=lambda kv: -kv[1])},
           "top_other": [(round(100 * v / tot, 2), n[:110], m) for v, n, m in unknown[:unk]]}
    f = sum(out["buckets"].get(b, 0.0) for b in OFFLOADABLE)
    # Whole non-memory block tail on a helper (the wave-strand idealization):
    # matrix work plus the ALU/LDS/issue steps a plan may legally contain.
    out["f_strand"] = sum(out["buckets"].get(b, 0.0) for b in
                          ("mma.arith", "mma.scale", "mma.issue", "valu", "salu", "lds"))
    out["ceiling_strand"] = 1 / (1 - out["f_strand"]) if out["f_strand"] < 0.999 else None
    # 0h-vs-4h scoring: at helpers=0 the whole plan system is off, not just MMA
    # offload, so the plan-replayed wait/issue work belongs in the denominator.
    out["f_plan"] = sum(out["buckets"].get(b, 0.0) for b in
                        ("mma.arith", "mma.scale", "mma.issue", "waitcheck", "issue"))
    out["ceiling_plan"] = 1 / (1 - out["f_plan"]) if out["f_plan"] < 0.999 else None
    out["f_plus_issue"] = f + out["buckets"].get("mma.issue", 0.0)
    out["ceiling_plus_issue"] = 1 / (1 - out["f_plus_issue"]) if out["f_plus_issue"] < 1 else None
    out["f_offloadable"] = f
    out["ceiling_inf"] = 1 / (1 - f) if f < 1 else None
    for H in (1, 2, 4, 7):
        out[f"ceiling_h{H}"] = 1 / max(1 - f, f / H)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--tsv", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--unk", type=int, default=0)
    a = ap.parse_args()
    res = []
    for s in a.sessions:
        if not os.path.exists(os.path.join(s, "cpu.db")):
            print(f"# skip {s}: no cpu.db", file=sys.stderr); continue
        r = analyze(s, a.unk)
        if r: res.append(r)
    keys = ["mma.arith", "mma.scale", "mma.issue", "vmem", "lds", "waitcheck",
            "issue", "valu", "salu", "transcend", "fenv", "sync", "libc", "stdlib", "host", "other"]
    hdr = ["case", "arch", "t_s", "cu_s", "cu/proc"] + keys + ["f_off", "ceil_inf", "ceil_+iss", "ceil_h1", "ceil_h4", "ceil_h7"]
    lines = ["\t".join(hdr)]
    for r in res:
        row = [r["case"], r["arch"], f"{r['t_s']:.3f}" if r["t_s"] else "", f"{r['cu_samples']/1000:.1f}k",
               f"{100*r['cu_share_of_proc']:.0f}%"]
        row += [f"{100*r['buckets'].get(k,0):.1f}" for k in keys]
        row += [f"{100*r['f_offloadable']:.1f}", f"{r['ceiling_inf']:.2f}", f"{r['ceiling_plus_issue']:.2f}",
                f"{r['ceiling_h1']:.2f}", f"{r['ceiling_h4']:.2f}", f"{r['ceiling_h7']:.2f}"]
        lines.append("\t".join(row))
    txt = "\n".join(lines)
    print(txt)
    if a.tsv: open(a.tsv, "w").write(txt + "\n")
    if a.json: json.dump(res, open(a.json, "w"), indent=1)
    if a.unk:
        for r in res:
            print(f"\n== unclassified, {r['case']}")
            for p, n, m in r["top_other"]:
                print(f"  {p:5.2f}%  {n}  [{m}]")


if __name__ == "__main__":
    main()
