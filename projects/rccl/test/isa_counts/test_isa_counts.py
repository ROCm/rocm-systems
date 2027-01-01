#!/usr/bin/env python3
"""Tests of the isa_counts library and the kernel ISA guards in goldens/.

AnalyzerTest, TdmAnalyzerTest, MetricsTest and GoldenLogicTest pin the asm parser and
the golden checks on hand-written input and need no compiler. GuardTest compiles each
golden entry (device code only: no GPU, no librccl.so) and fails on any check that
does not hold. CI runs this in the `guards` phase of test/host/run_host_tests.sh,
where the "toolchain": "tdm" entries skip until CI has a ROCm with amd_gfx1250_TDM.h.

Environment: as isa_counts.py, plus RCCL_ISA_TEST_ALLOW_SKIP=1 to skip instead of
fail without a compiler or tree.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import isa_counts
from asm_metrics import _spills, _wait_keep, analyze, analyze_tdm_deep_loop
from asm_metrics import find_functions, function_name, kernel_metrics

ALLOW_SKIP = os.environ.get("RCCL_ISA_TEST_ALLOW_SKIP") == "1"
PROBE_KERNEL = "SymkPeerPointerProbe"


class AnalyzerTest(unittest.TestCase):
    """Pins analyze() on hand-written asm."""

    GFX9 = textwrap.dedent("""\
        SymkPeerPointerProbe:           ; @SymkPeerPointerProbe
            global_load_dwordx2 v[0:1], v[2:3], off
            s_waitcnt vmcnt(0)
        .LBB0_1:                        ; =>This Inner Loop Header: Depth=1
            global_load_dwordx2 v[4:5], v6, s[0:1] offset:96
            s_waitcnt vmcnt(1)
            flat_load_dword v7, v[4:5]
            s_waitcnt vmcnt(0)
            global_store_dwordx4 v[0:1], v[8:11], off sc0 sc1
            s_cbranch_scc1 .LBB0_1
        ; %bb.2:
            s_waitcnt vmcnt(0)
            s_endpgm
        .Lfunc_end0:
        """)

    def test_gfx9_counts_in_loop_waits_that_retire_a_store(self):
        r = analyze(self.GFX9, PROBE_KERNEL)
        self.assertEqual(r["loops"], 1)
        self.assertEqual(r["loop_stores"], 1)
        self.assertEqual(len(r["loop_loads"]), 2)
        # vmcnt(1) retires the store of the previous iteration; vmcnt(0) retires
        # only loads. The waits before and after the loop are not counted.
        self.assertEqual(r["stall_waits"], ["s_waitcnt vmcnt(1)"])
        self.assertEqual(r["calls"], [])
        # A store waited for in its own iteration is not in flight at the next one.
        asm = self.GFX9.replace(
            "off sc0 sc1\n", "off sc0 sc1\n    s_waitcnt vmcnt(0)\n"
        )
        self.assertEqual(
            analyze(asm, PROBE_KERNEL)["stall_waits"], ["s_waitcnt vmcnt(0)"]
        )

    def test_gfx9_wait_that_leaves_the_store_in_flight_is_not_a_stall(self):
        # vmcnt(2) leaves the previous iteration's store in flight; vmcnt(0) retires it.
        asm = self.GFX9.replace("s_waitcnt vmcnt(1)", "s_waitcnt vmcnt(2)")
        r = analyze(asm, PROBE_KERNEL)
        self.assertEqual(r["stall_waits"], ["s_waitcnt vmcnt(0)"])

    def test_store_free_loop_drains_no_store(self):
        # The store before the loop is retired before it: the loop's waits retire loads only.
        asm = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
                global_store_dwordx4 v[0:1], v[8:11], off
                WAIT
            .LBB0_1:                    ; =>This Inner Loop Header: Depth=1
                global_load_dwordx2 v[4:5], v6, s[0:1]
                WAIT
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        for wait in ("s_waitcnt vmcnt(0)", "s_wait_storecnt 0x0", "s_wait_loadcnt 0x0"):
            with self.subTest(wait=wait):
                r = analyze(asm.replace("WAIT", wait), PROBE_KERNEL)
                expect = ["s_wait_loadcnt 0x0"] if "load" in wait else []
                self.assertEqual(r["stall_waits"], expect)

    def test_rotated_loop_counts_its_latch_store_once(self):
        # The latch BB0_1 is laid out before the header BB0_2; it is entered over the back
        # edge. One store per iteration, as in the same loop laid out in order.
        rotated = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
                s_branch .LBB0_2
            .LBB0_1:                    ;   in Loop: Header=BB0_2 Depth=1
                global_store_b128 v[2:3], v[10:13], off
            .LBB0_2:                    ; =>This Inner Loop Header: Depth=1
                WAIT
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        in_order = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
            .LBB0_1:                    ; =>This Inner Loop Header: Depth=1
                WAIT
                global_store_b128 v[2:3], v[10:13], off
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        for wait, stalls in (
            ("s_wait_storecnt 0x1", False),
            ("s_wait_storecnt 0x0", True),
        ):
            for asm in (rotated, in_order):
                with self.subTest(wait=wait, rotated=asm is rotated):
                    r = analyze(asm.replace("WAIT", wait), PROBE_KERNEL)
                    self.assertEqual(r["stall_waits"], [wait] if stalls else [])

    def test_wait_on_one_side_of_an_if_else_keeps_the_other_sides_store(self):
        asm = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
            .LBB0_1:                    ; =>This Inner Loop Header: Depth=1
                s_cbranch_scc1 .LBB0_3
            ; %bb.2:                    ;   in Loop: Header=BB0_1 Depth=1
                global_store_b128 v[2:3], v[10:13], off
                s_branch .LBB0_4
            .LBB0_3:                    ;   in Loop: Header=BB0_1 Depth=1
                s_wait_storecnt 0x0
            .LBB0_4:                    ;   in Loop: Header=BB0_1 Depth=1
                s_wait_storecnt_dscnt 0x0
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        # The else wait runs without the then store; the join wait retires it.
        r = analyze(asm, PROBE_KERNEL)
        self.assertEqual(r["stall_waits"], ["s_wait_storecnt_dscnt 0x0"])
        # Without the join wait the then store reaches the next iteration's else wait.
        r = analyze(asm.replace("    s_wait_storecnt_dscnt 0x0\n", ""), PROBE_KERNEL)
        self.assertEqual(r["stall_waits"], ["s_wait_storecnt 0x0"])

    def test_nested_and_split_loops_seed_their_back_edges(self):
        # One iteration of BB0_1 runs the inner loop BB0_2, which stores and jumps back;
        # its store is in flight when BB0_2 exits, and so at BB0_1's back edge.
        nested = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
            .LBB0_1:                    ; =>This Loop Header: Depth=1
                s_wait_storecnt 0x0
            .LBB0_2:                    ;   Parent Loop BB0_1 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
                s_cbranch_scc1 .LBB0_4
            ; %bb.3:                    ;   in Loop: Header=BB0_2 Depth=2
                global_store_b128 v[2:3], v[10:13], off
                s_branch .LBB0_2
            .LBB0_4:                    ;   in Loop: Header=BB0_1 Depth=1
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        self.assertEqual(
            analyze(nested, PROBE_KERNEL)["stall_waits"], ["s_wait_storecnt 0x0"]
        )
        # The inner back edge is not BB0_1's: its store is waited for before BB0_1's.
        nested = nested.replace(
            ".LBB0_4:                    ;   in Loop: Header=BB0_1 Depth=1\n",
            ".LBB0_4:                    ;   in Loop: Header=BB0_1 Depth=1\n"
            "    s_wait_storecnt 0x0\n",
        )
        nested = nested.replace("    s_branch .LBB0_2", "    s_cbranch_scc1 .LBB0_2")
        self.assertEqual(
            analyze(nested, PROBE_KERNEL)["stall_waits"], ["s_wait_storecnt 0x0"]
        )
        # The exit block %bb.3 is laid out inside the loop: the store of %bb.2 falls into
        # it, not into .LBB0_4, and .LBB0_5 waits for it, so no store reaches BB0_1.
        split = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
            .LBB0_1:                    ; =>This Inner Loop Header: Depth=1
                s_wait_storecnt 0x0
                s_cbranch_scc1 .LBB0_4
            ; %bb.2:                    ;   in Loop: Header=BB0_1 Depth=1
                global_store_b128 v[2:3], v[10:13], off
                s_cbranch_scc1 .LBB0_5
            ; %bb.3:
                s_endpgm
            .LBB0_4:                    ;   in Loop: Header=BB0_1 Depth=1
                s_cbranch_scc1 .LBB0_1
            .LBB0_5:                    ;   in Loop: Header=BB0_1 Depth=1
                s_wait_storecnt 0x0
                s_branch .LBB0_1
            .Lfunc_end0:
            """)
        self.assertEqual(
            analyze(split, PROBE_KERNEL)["stall_waits"], ["s_wait_storecnt 0x0"]
        )

    def test_paths_join_at_their_newest_event(self):
        # Then: two loads; else: one store. At the join vmcnt(1) keeps the store (else)
        # or the second load (then) in flight and retires a store on neither path.
        asm = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
            .LBB0_1:                    ; =>This Inner Loop Header: Depth=1
                s_cbranch_scc1 .LBB0_3
            ; %bb.2:                    ;   in Loop: Header=BB0_1 Depth=1
                global_load_dwordx2 v[4:5], v6, s[0:1]
                global_load_dwordx2 v[6:7], v6, s[0:1]
                s_branch .LBB0_4
            .LBB0_3:                    ;   in Loop: Header=BB0_1 Depth=1
                global_store_dwordx4 v[0:1], v[8:11], off
            .LBB0_4:                    ;   in Loop: Header=BB0_1 Depth=1
                s_waitcnt vmcnt(1)
                s_waitcnt vmcnt(0)
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        self.assertEqual(
            analyze(asm, PROBE_KERNEL)["stall_waits"], ["s_waitcnt vmcnt(0)"]
        )

    def test_gfx12_counts_in_loop_waits_for_in_loop_loads(self):
        asm = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
                global_load_b64 v[8:9], v0, s[20:21]
            .LBB0_1:                    ; =>This Loop Header: Depth=1
                s_wait_loadcnt 0x0
                global_store_b128 v[2:3], v[42:45], off th:TH_STORE_NT
            .LBB0_2:                    ;   Parent Loop BB0_1 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
                global_load_b64 v[2:3], v57, s[80:81] offset:96
                s_wait_loadcnt_dscnt 0x0
                s_swap_pc_i64 s[30:31], s[16:17]
                s_cbranch_scc1 .LBB0_2
            .Lfunc_end0:
            """)
        r = analyze(asm, PROBE_KERNEL)
        self.assertEqual(r["loops"], 2)
        self.assertEqual(r["loop_stores"], 1)
        self.assertEqual(len(r["loop_loads"]), 1)
        # The header wait only retires the load issued before the loop, so it
        # costs the first iteration alone.
        self.assertEqual(r["stall_waits"], ["s_wait_loadcnt_dscnt 0x0"])
        self.assertEqual(len(r["calls"]), 1)

    def test_gfx12_combined_wait_reads_loadcnt_from_bits_13_8(self):
        asm = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
                global_load_b64 v[8:9], v0, s[20:21]
            .LBB0_1:                    ; =>This Inner Loop Header: Depth=1
                global_load_b64 v[2:3], v57, s[80:81]
                global_load_b64 v[4:5], v57, s[80:81] offset:8
                s_wait_loadcnt_dscnt 0x201
                s_wait_loadcnt_dscnt 0x100
                s_wait_storecnt_dscnt 0x100
                global_store_b128 v[2:3], v[42:45], off th:TH_STORE_NT
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        r = analyze(asm, PROBE_KERNEL)
        # loadcnt 2 retires only the load from before the loop, loadcnt 1 the
        # first in-loop one. storecnt 1 leaves the back-edge store in flight.
        self.assertEqual(r["stall_waits"], ["s_wait_loadcnt_dscnt 0x100"])

    def test_gfx12_counts_in_loop_waits_that_retire_a_store(self):
        asm = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
            .LBB0_1:                    ; =>This Inner Loop Header: Depth=1
                global_store_b128 v[2:3], v[10:13], off th:TH_STORE_NT
                global_store_b128 v[2:3], v[14:17], off th:TH_STORE_NT
                WAIT
                s_cbranch_scc1 .LBB0_1
            .Lfunc_end0:
            """)
        # Two stores and the one from the previous iteration are in flight.
        stalls = ["s_wait_storecnt 0x2", "s_wait_storecnt_dscnt 0x1"]
        for wait in stalls + ["s_wait_storecnt 0x3", "s_wait_storecnt_dscnt 0x300"]:
            with self.subTest(wait=wait):
                r = analyze(asm.replace("WAIT", wait), PROBE_KERNEL)
                self.assertEqual(r["stall_waits"], [wait] if wait in stalls else [])

    def test_wait_keep_decodes_simm16(self):
        self.assertEqual(_wait_keep("s_wait_loadcnt_dscnt", "0x201", "loadcnt"), 2)
        self.assertEqual(_wait_keep("s_wait_loadcnt_dscnt", "0x201", "dscnt"), 1)
        self.assertEqual(_wait_keep("s_wait_storecnt_dscnt", "0x100", "dscnt"), 0)
        self.assertIsNone(_wait_keep("s_wait_storecnt_dscnt", "0x100", "loadcnt"))
        self.assertEqual(_wait_keep("s_wait_loadcnt", "0x3", "loadcnt"), 3)
        self.assertIsNone(_wait_keep("s_wait_loadcnt", "0x0", "dscnt"))
        self.assertIsNone(_wait_keep("s_waitcnt", "vmcnt(0)", "loadcnt"))

    def test_per_loop_counts_each_access_in_its_innermost_loop(self):
        asm = textwrap.dedent("""\
            SymkPeerPointerProbe:       ; @SymkPeerPointerProbe
                global_store_dwordx4 v[0:1], v[8:11], off
            .LBB0_1:                    ; =>This Loop Header: Depth=1
                global_load_dwordx2 v[4:5], v6, s[0:1]
                global_store_dwordx4 v[0:1], v[8:11], off
            .LBB0_2:                    ;   Parent Loop BB0_1 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
                global_store_dwordx4 v[0:1], v[8:11], off
                global_store_dwordx4 v[0:1], v[8:11], off offset:16
                global_atomic_add v[0:1], v2, off
                global_atomic_add v3, v[0:1], v2, off sc0
                s_cbranch_scc1 .LBB0_2
            ; %bb.3:                    ;   in Loop: Header=BB0_1 Depth=1
                global_load_dwordx2 v[4:5], v6, s[0:1] offset:8
                s_cbranch_scc1 .LBB0_1
            .LBB0_4:                    ; =>This Inner Loop Header: Depth=1
                global_load_dwordx2 v[4:5], v6, s[0:1]
                s_cbranch_scc1 .LBB0_4
            .Lfunc_end0:
            """)
        r = analyze(asm, PROBE_KERNEL)
        # [stores, loads]: a non-returning atomic is a store, a returning one a
        # load; the inner loop's accesses are not added to its parent's.
        expect = {"BB0_1": [1, 2], "BB0_2": [3, 1], "BB0_4": [0, 1]}
        self.assertEqual(dict(r["per_loop"]), expect)
        self.assertEqual(
            (r["loops"], r["loop_stores"], len(r["loop_loads"])), (3, 4, 4)
        )
        self.assertEqual(
            (r["counts"]["vmem_stores"], r["counts"]["loop_vmem_stores"]), (5, 4)
        )

    def test_missing_symbol(self):
        self.assertIsNone(analyze(self.GFX9, "SomethingElse"))


class TdmAnalyzerTest(unittest.TestCase):
    """Pins analyze_tdm_deep_loop() on hand-written gfx12 asm."""

    # Work loop BB0_1 > deep loop BB0_2 (reads LDS) > tile-load loop BB0_3
    # (TDM). BB0_4 reads LDS without TDM and stays out of the deep loop.
    ASM = textwrap.dedent("""\
        SymkTdmProbe_TmaLD_avg_f32:     ; @SymkTdmProbe_TmaLD_avg_f32
            ds_load_b128 v[0:3], v9
            s_wait_dscnt 0x0
        .LBB0_1:                        ; =>This Loop Header: Depth=1
            s_wait_kmcnt 0x0
        .LBB0_2:                        ;   Parent Loop BB0_1 Depth=1
                                        ; =>  This Loop Header: Depth=2
            ds_load_b128 v[4:7], v9
            ds_load_b128 v[8:11], v9 offset:512
            s_wait_dscnt 0x1
            s_wait_dscnt 0x0
        .LBB0_3:                        ;   Parent Loop BB0_1 Depth=1
                                        ;     Parent Loop BB0_2 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
            tensor_load_to_lds s[12:15], s[16:23]
            s_cbranch_execnz .LBB0_3
        ; %bb.4:                        ;   in Loop: Header=BB0_2 Depth=2
            ds_load_b128 v[4:7], v9
            s_wait_dscnt 0x0
            ds_load_b128 v[4:7], v9 offset:512
            s_wait_loadcnt_dscnt 0x100
            scratch_load_b32 v1, off, off offset:4
            ds_store_b128 v9, v[4:7]
            ds_load_b128 v[4:7], v9 offset:1024
            s_wait_dscnt 0x1
            s_wait_dscnt 0x0
            s_cbranch_scc1 .LBB0_2
        ; %bb.5:                        ;   in Loop: Header=BB0_1 Depth=1
            s_cbranch_scc1 .LBB0_1
        .LBB0_4:                        ; =>This Inner Loop Header: Depth=1
            ds_load_b128 v[4:7], v9
            s_wait_dscnt 0x0
            s_cbranch_scc1 .LBB0_4
        .Lfunc_end0:
        ; TotalNumSgprs: 107
        ; NumVgprs: 123
        ; ScratchSize: 20
        ; Occupancy: 8
        """)
    KERNEL = "SymkTdmProbe_TmaLD_avg_f32"

    def test_deep_loop_counts(self):
        r = analyze_tdm_deep_loop(self.ASM, self.KERNEL)
        # BB0_2 and BB0_3: not the work loop, not the non-TDM loop BB0_4.
        self.assertEqual(r["region_loops"], 2)
        self.assertEqual((r["tdm_loads"], r["tdm_loads_all"]), (1, 1))
        self.assertEqual(r["lds_reads"], 5)
        # The first pair overlaps. Each later read is waited for alone; a store
        # ahead of the last one is not a read in flight.
        self.assertEqual(r["serialized"], 3)
        self.assertEqual(r["loop_scratch"], 1)
        self.assertIsNone(analyze_tdm_deep_loop(self.ASM, "SomethingElse"))

    def test_serial_group(self):
        # Waiting for the first pair at once serializes it too, a group of 3 does not.
        pair = self.ASM.replace("    s_wait_dscnt 0x1\n", "", 1)
        third = "    ds_load_b128 v[12:15], v9 offset:768\n    s_wait_dscnt 0x0\n"
        triple = pair.replace(
            "offset:512\n    s_wait_dscnt 0x0\n", "offset:512\n" + third, 1
        )
        for asm, serial_group, serialized in (
            (pair, 2, 5),
            (pair, 1, 3),
            (triple, 2, 3),
            (triple, 3, 6),
        ):
            with self.subTest(asm=asm is pair, serial_group=serial_group):
                r = analyze_tdm_deep_loop(asm, self.KERNEL, serial_group)
                self.assertEqual(r["serialized"], serialized)
        defaults = [
            analyze_tdm_deep_loop(a, self.KERNEL)["serialized"] for a in (pair, triple)
        ]
        self.assertEqual(defaults, [5, 3])

    def test_no_tdm_means_no_deep_loop(self):
        asm = self.ASM.replace("tensor_load_to_lds", "s_nop 0 ;")
        r = analyze_tdm_deep_loop(asm, self.KERNEL)
        self.assertEqual((r["region_loops"], r["lds_reads"]), (0, 0))


KERNEL_SYM = "_Z30ncclSymkDevKernel_AllGather_LL21ncclSymkDevWorkArgs4K"
METRICS_ASM = textwrap.dedent(f"""\
        .type	{KERNEL_SYM},@function
    {KERNEL_SYM}:  ; @{KERNEL_SYM}
        s_load_dwordx2 s[0:1], s[4:5], 0x0
        ds_write_b32 v0, v1
    .LBB0_1:                        ; =>This Inner Loop Header: Depth=1
        s_load_dword s2, s[0:1], 0x8
        ds_read_b32 v2, v0
        global_load_dwordx4 v[4:7], v3, s[0:1]
        STORES
        s_cbranch_scc1 .LBB0_1
    .Lfunc_end0:
    ; TotalNumSgprs: 24
    ; NumVgprs: 40
    ; ScratchSize: 0
    ; Occupancy: 8
        .type	other,@function
    amdhsa.kernels:
      - .name:           {KERNEL_SYM}
        .sgpr_spill_count: 2
        .vgpr_spill_count: 0
    """)


class MetricsTest(unittest.TestCase):
    """Pins kernel_metrics() and the kernel lookup on hand-written asm."""

    def test_metrics(self):
        store = "    global_store_dwordx4 v[8:9], v[4:7], off\n"
        asm = METRICS_ASM.replace("    STORES\n", store * 8)
        m, evidence = kernel_metrics(asm, KERNEL_SYM)
        expect = dict(
            loops=1, smem_loads=2, loop_smem_loads=1, lds_stores=1, lds_loads=1
        )
        expect.update(loop_lds_stores=0, loop_vmem_stores=8, store_loops=1, calls=0)
        expect.update(
            store_loop_max_vmem_loads=1, loop_store_drain_waits=0, tdm_loads=0
        )
        expect.update(vgpr=40, sgpr=24, occupancy=8, vgpr_spill=0, sgpr_spill=2)
        self.assertEqual({k: m[k] for k in expect}, expect)
        self.assertEqual(
            evidence["store_loop_max_vmem_loads"], ["BB0_1: 8 stores, 1 loads"]
        )
        m, _ = kernel_metrics(asm.replace(store, "", 1), KERNEL_SYM)
        self.assertEqual((m["store_loops"], m["store_loop_max_vmem_loads"]), (0, None))
        self.assertEqual(kernel_metrics(asm, "absent"), (None, None))

    def test_tdm_metrics(self):
        # Six more TDM loads outside the deep loop and eight scratch accesses in it make
        # every tdm_* value distinct, so each metric is pinned to its own count.
        tdm = "    tensor_load_to_lds s[12:15], s[16:23]\n"
        scratch = "    scratch_load_b32 v1, off, off offset:4\n"
        asm = TdmAnalyzerTest.ASM.replace(".LBB0_1:", tdm * 6 + ".LBB0_1:", 1)
        asm = asm.replace(scratch, scratch * 8)
        m, _ = kernel_metrics(asm, TdmAnalyzerTest.KERNEL)
        expect = dict(tdm_loads=7, tdm_loop_loops=2, tdm_loop_tdm_loads=1)
        expect.update(
            tdm_loop_lds_reads=5, tdm_loop_lds_serialized=3, tdm_loop_scratch=8
        )
        expect.update(vgpr=123, sgpr=107, occupancy=8, scratch=20)
        self.assertEqual({k: m[k] for k in expect}, expect)
        pair = asm.replace("    s_wait_dscnt 0x1\n", "", 1)
        m, _ = kernel_metrics(pair, TdmAnalyzerTest.KERNEL, serial_group=1)
        self.assertEqual(m["tdm_loop_lds_serialized"], 3)

    def test_calls_on_gfx9_and_gfx1250(self):
        # gfx1250 prints s_swappc_b64 and s_call_b64 as s_swap_pc_i64 and s_call_i64.
        # s_setpc_b64 (s_set_pc_i64 on gfx1250) is a return, not a call.
        for line, calls in (
            ("s_swappc_b64 s[30:31], s[16:17]", 1),
            ("s_call_b64 s[30:31], callee", 1),
            ("s_swap_pc_i64 s[30:31], s[16:17]", 1),
            ("s_call_i64 s[30:31], callee", 1),
            ("s_setpc_b64 s[30:31]", 0),
            ("s_set_pc_i64 s[30:31]", 0),
        ):
            with self.subTest(line=line):
                asm = METRICS_ASM.replace("    STORES\n", f"    {line}\n")
                self.assertEqual(kernel_metrics(asm, KERNEL_SYM)[0]["calls"], calls)

    def test_store_loop_needs_8_stores_of_its_own(self):
        store = "    global_store_dwordx4 v[8:9], v[4:7], off\n"
        load = "    global_load_dwordx4 v[4:7], v3, s[0:1]\n"
        # BB0_1 keeps 4 stores, its child BB0_2 has 4 more and 5 loads: 8 in the
        # nest, but no loop has 8 of its own, so there is no store loop.
        inner = (
            ".LBB0_2:                        ;   Parent Loop BB0_1 Depth=1\n"
            "                                ; =>  This Inner Loop Header: Depth=2\n"
            + store * 4
            + load * 5
            + "    s_cbranch_scc1 .LBB0_2\n"
            "; %bb.3:                        ;   in Loop: Header=BB0_1 Depth=1\n"
        )
        asm = METRICS_ASM.replace("Inner Loop Header", "Loop Header")
        m, _ = kernel_metrics(
            asm.replace("    STORES\n", store * 4 + inner), KERNEL_SYM
        )
        self.assertEqual((m["loops"], m["loop_vmem_stores"]), (2, 8))
        self.assertEqual((m["store_loops"], m["store_loop_max_vmem_loads"]), (0, None))
        # With 8 stores in BB0_1, only its own load counts, not BB0_2's 5.
        asm = asm.replace("    STORES\n", store * 8 + inner)
        m, _ = kernel_metrics(asm, KERNEL_SYM)
        self.assertEqual((m["store_loops"], m["store_loop_max_vmem_loads"]), (1, 1))
        # min_loop_stores sets the unroll: with 4, BB0_2 is a store loop too.
        m, _ = kernel_metrics(asm, KERNEL_SYM, min_loop_stores=4)
        self.assertEqual((m["store_loops"], m["store_loop_max_vmem_loads"]), (2, 5))
        m, _ = kernel_metrics(asm, KERNEL_SYM, min_loop_stores=9)
        self.assertEqual((m["store_loops"], m["store_loop_max_vmem_loads"]), (0, None))

    def test_spills_come_from_the_kernel_entry(self):
        asm = "\n  - .name:           other\n    .vgpr_spill_count: 9\n"
        asm += "  - .name:           k\n    .sgpr_spill_count: 3\n"
        asm += "    .vgpr_spill_count: 0\n"
        self.assertEqual(_spills(asm, "k"), (0, 3))
        self.assertIsNone(_spills(asm, "missing"))

    def test_find_functions_by_name_or_glob(self):
        self.assertEqual(function_name(KERNEL_SYM), "ncclSymkDevKernel_AllGather_LL")
        self.assertEqual(function_name("SymkPeerPointerProbe"), "SymkPeerPointerProbe")
        found = {"ncclSymkDevKernel_AllGather_LL": KERNEL_SYM}
        self.assertEqual(
            find_functions(METRICS_ASM, "ncclSymkDevKernel_AllGather_LL"), found
        )
        self.assertEqual(find_functions(METRICS_ASM, "*_All*"), found)
        self.assertEqual(find_functions(METRICS_ASM, "ncclSymkDevKernel_AllGather"), {})


class GoldenLogicTest(unittest.TestCase):
    """Pins the checks, --update and the golden file format without a compiler."""

    ENTRY = {
        "name": "occ",
        "tu": {"source": "k.cpp"},
        "kernels": ["ncclSymkDevKernel_AllGather_*"],
        "arches": ["gfx942"],
        "checks": {"occupancy": "floor", "store_loops": {"max": 0}},
    }

    def tmpdir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def run_check(
        self, golden=None, occupancy=8, update=False, stores=0, rc=0, kernel=None
    ):
        tmp = self.tmpdir()
        entry = dict(self.ENTRY, **({"golden": golden} if golden else {}))
        g = isa_counts.Golden(os.path.join(tmp, "g.json"), [entry])
        tc = isa_counts.Toolchain("default", "clang", None)
        tc.key = "7.2"
        runner = isa_counts.Runner(isa_counts.Tree(tmp), tmp, 1, (tc, tc))
        asm = METRICS_ASM.replace("Occupancy: 8", f"Occupancy: {occupancy}")
        store = "    global_store_dwordx4 v[8:9], v[4:7], off\n"
        asm = asm.replace("    STORES\n", store * stores)
        if kernel:
            asm = asm.replace(
                KERNEL_SYM, f"_Z{len(kernel)}{kernel}21ncclSymkDevWorkArgs4K"
            )
        result = isa_counts.Result(g, entry, tc)
        work = [("gfx942", [entry["tu"]], entry["kernels"])]
        compiled = (rc, "", "error: boom") if rc else (0, asm, "")
        runner._check(
            result,
            work,
            {(tc, "gfx942", os.path.join(tmp, "k.cpp")): compiled},
            update,
        )
        return result, entry

    def test_rocm_version_reads_the_core_layout(self):
        tmp = self.tmpdir()
        self.assertIsNone(isa_counts.rocm_version(tmp))
        os.makedirs(os.path.join(tmp, "core", ".info"))
        with open(os.path.join(tmp, "core", ".info", "version"), "w") as f:
            f.write("10.3.0-20261103\n")
        self.assertEqual(isa_counts.rocm_version(tmp), (10, 3, 0))
        # The top-level file wins when both exist, as in CMakeLists.txt.
        os.makedirs(os.path.join(tmp, ".info"))
        with open(os.path.join(tmp, ".info", "version"), "w") as f:
            f.write("7.2.4\n")
        self.assertEqual(isa_counts.rocm_version(tmp), (7, 2, 4))

    def test_generate_failure_shows_its_output(self):
        tmp = self.tmpdir()
        tree = isa_counts.Tree(tmp)
        tree.symk_generate = os.path.join(tmp, "generate.py")
        with open(tree.symk_generate, "w") as f:
            f.write(
                "import sys\nsys.stderr.write('no such arch gfx999\\n')\nsys.exit(3)\n"
            )
        runner = isa_counts.Runner(tree, tmp, 1, (None, None))
        with self.assertRaisesRegex(
            RuntimeError, r"failed \(3\):\nno such arch gfx999"
        ):
            runner._generate(os.path.join(tmp, "out"), "gfx999")

    def test_policies(self):
        self.assertEqual(
            isa_counts.check("exact", 3, 3), (True, "== 3 (exact, golden)")
        )
        self.assertFalse(isa_counts.check("floor", 6, 7)[0])
        self.assertTrue(isa_counts.check("ceiling", 6, 7)[0])
        self.assertEqual(
            isa_counts.check({"max": 0}, 2, None), (False, "<= 0 (max, fixed limit)")
        )
        self.assertFalse(isa_counts.check("exact", 3, None)[0])
        # Limits are inclusive: min and floor pass at the value, max and ceiling too.
        for policy, recorded in (({"min": 8}, None), ("floor", 8)):
            self.assertTrue(isa_counts.check(policy, 8, recorded)[0])
            self.assertFalse(isa_counts.check(policy, 7, recorded)[0])
        for policy, recorded in (({"max": 8}, None), ("ceiling", 8)):
            self.assertTrue(isa_counts.check(policy, 8, recorded)[0])
            self.assertFalse(isa_counts.check(policy, 9, recorded)[0])

    def test_floor_failure_names_kernel_values_and_update_command(self):
        golden = {
            "7.2": {"gfx942": {"ncclSymkDevKernel_AllGather_LL": {"occupancy": 9}}}
        }
        result, _ = self.run_check(golden)
        self.assertEqual(result.status, "fail")
        self.assertIn(
            "gfx942 (ROCm 7.2) ncclSymkDevKernel_AllGather_LL: occupancy = 8, ",
            result.report(),
        )
        self.assertIn("expected >= 9 (floor, golden)", result.report())
        self.assertRegex(
            result.report(),
            r"RCCL_BUILD_DIR=\S+ python3 \S+isa_counts.py --update \S+g.json",
        )
        self.assertEqual(self.run_check(golden, occupancy=10)[0].status, "ok")

    def test_update_records_values_but_not_fixed_limits(self):
        result, entry = self.run_check(update=True, stores=8)
        self.assertEqual(
            entry["golden"],
            {"7.2": {"gfx942": {"ncclSymkDevKernel_AllGather_LL": {"occupancy": 8}}}},
        )
        self.assertEqual(result.status, "fail")
        self.assertIn(
            "store_loops = 1, expected <= 0 (max, fixed limit)", result.report()
        )

    def test_update_keeps_other_rocm_sections_and_arches(self):
        kernel = "ncclSymkDevKernel_AllGather_LL"
        other = {"gfx942": {kernel: {"occupancy": 4}}}
        golden = {
            "10.2": other,
            "7.2": {
                "gfx950": {kernel: {"occupancy": 5}},
                "gfx942": {kernel: {"occupancy": 9}},
            },
        }
        # Recorded values are rewritten, not checked: floor 9 and 8 measured is no failure.
        result, entry = self.run_check(golden, update=True)
        self.assertEqual(result.status, "ok")
        self.assertEqual(list(entry["golden"]), ["7.2", "10.2"])
        self.assertEqual(entry["golden"]["10.2"], other)
        self.assertEqual(
            entry["golden"]["7.2"],
            {
                "gfx942": {kernel: {"occupancy": 8}},
                "gfx950": {kernel: {"occupancy": 5}},
            },
        )
        warning = "warning: --update moved the occupancy floor of gfx942 (ROCm 7.2) "
        self.assertIn(warning + f"{kernel} from 9 to 8", result.report())
        # Raising a floor tightens it: no warning.
        result, _ = self.run_check(golden, occupancy=10, update=True)
        self.assertNotIn("warning", result.report())

    def test_update_warns_when_a_ceiling_rises(self):
        kernel = "ncclSymkDevKernel_AllGather_LL"
        self.ENTRY = dict(self.ENTRY, checks={"vgpr": "ceiling"})
        for was, warns in ((30, True), (40, False), (50, False)):
            with self.subTest(was=was):
                golden = {"7.2": {"gfx942": {kernel: {"vgpr": was}}}}
                result, entry = self.run_check(golden, update=True)
                self.assertEqual(entry["golden"]["7.2"]["gfx942"][kernel], {"vgpr": 40})
                self.assertEqual("ceiling of gfx942" in result.report(), warns)

    def test_update_keeps_an_arch_whose_compile_failed(self):
        # One TU of the unit fails: its kernels must keep their recorded values.
        tmp = self.tmpdir()
        rs = "ncclSymkDevKernel_ReduceScatter_LD_sum_f32"
        recorded = {
            "ncclSymkDevKernel_AllGather_LL": {"occupancy": 9},
            rs: {"occupancy": 4},
        }
        tus = [{"source": "a.cpp"}, {"source": "b.cpp"}]
        entry = dict(self.ENTRY, tu=tus, kernels=["ncclSymkDevKernel_*"])
        tc = isa_counts.Toolchain("default", "clang", None)
        tc.key = "7.2"
        runner = isa_counts.Runner(isa_counts.Tree(tmp), tmp, 1, (tc, tc))
        compiled = {
            (tc, "gfx942", os.path.join(tmp, "a.cpp")): (0, METRICS_ASM, ""),
            (tc, "gfx942", os.path.join(tmp, "b.cpp")): (1, "", "error: boom"),
        }
        # With no 7.2 golden yet, nothing is recorded either, not even an empty section.
        for key in ("7.2", "10.2"):
            golden = {key: {"gfx942": dict(recorded)}}
            entry["golden"] = dict(golden)
            g = isa_counts.Golden(os.path.join(tmp, "g.json"), [entry])
            result = isa_counts.Result(g, entry, tc)
            work = [("gfx942", tus, entry["kernels"])]
            runner._check(result, work, compiled, True)
            self.assertEqual(result.status, "fail")
            self.assertIn("--update kept the gfx942 golden (ROCm 7.2)", result.report())
            self.assertEqual(entry["golden"], golden)

    def test_update_does_not_save_a_failed_run(self):
        path = os.path.join(self.tmpdir(), "g.json")
        before = isa_counts.dump_json({"entries": [self.ENTRY]}) + "\n"

        def run(runner, goldens, arches, update):
            # What --update does to the entry, then the run's status.
            (entry,) = goldens[0].entries
            entry["golden"] = {"7.2": {}}
            result = isa_counts.Result(goldens[0], entry, runner.default)
            result.add(status, status)
            return [result]

        for status in ("fail", "ok"):
            with open(path, "w") as f:
                f.write(before)
            with self.subTest(status=status), mock.patch.object(
                isa_counts.Runner, "run", run
            ), mock.patch("sys.stdout"):
                rc = isa_counts.main(
                    [path, "--update", "--build-dir", os.path.dirname(path)]
                )
                with open(path) as f:
                    saved = f.read() != before
                self.assertEqual(
                    (rc, saved), (1, False) if status == "fail" else (0, True)
                )

    def test_json_mode_prints_only_json_on_stdout(self):
        path = os.path.join(self.tmpdir(), "g.json")
        with open(path, "w") as f:
            f.write(isa_counts.dump_json({"entries": [self.ENTRY]}) + "\n")
        metrics = {"gfx942": {"K": {"occupancy": 8, "calls": 0}}}

        def run(runner, goldens, arches, update):
            (entry,) = goldens[0].entries
            result = isa_counts.Result(goldens[0], entry, runner.default)
            result.metrics = metrics
            result.add("fail", "gfx942 K: occupancy = 8, expected >= 9")
            result.update_command = "python3 isa_counts.py --update g.json"
            return [result]

        for update in ([], ["--update"]):
            out, err = io.StringIO(), io.StringIO()
            with self.subTest(update=update), mock.patch.object(
                isa_counts.Runner, "run", run
            ), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = isa_counts.main([path, "--json", "--build-dir", path, *update])
                self.assertEqual(rc, 1)
                self.assertEqual(json.loads(out.getvalue()), {"occ": metrics})
                self.assertRegex(err.getvalue(), r"^== occ \(ROCm .*\): FAIL\n")
                self.assertIn("--update g.json", err.getvalue())
                self.assertEqual("goldens not updated" in err.getvalue(), bool(update))

    def test_golden_file_by_path_name_or_stem(self):
        tmp = self.tmpdir()
        path = os.path.join(tmp, "a.json")
        with open(path, "w") as f:
            json.dump({"entries": [self.ENTRY]}, f)
        with mock.patch.object(isa_counts, "GOLDEN_DIR", tmp):
            for name in (path, "a.json", "a"):
                with self.subTest(name=name):
                    self.assertEqual(isa_counts.golden_path(name), path)
                    (golden,) = isa_counts.golden_files([name])
                    self.assertEqual((golden.path, len(golden.entries)), (path, 1))
            self.assertIsNone(isa_counts.golden_path("occ"))
            self.assertEqual(isa_counts.golden_files(["occ"])[0].entries, [self.ENTRY])
            with self.assertRaisesRegex(SystemExit, "no golden file b.json"):
                isa_counts.golden_path("b.json")
            with self.assertRaisesRegex(SystemExit, "no entry named b"):
                isa_counts.golden_files(["b"])

    def test_update_command_sets_the_toolchain_env(self):
        tmp = self.tmpdir()
        default = isa_counts.Toolchain(
            "default", "cc", "/r", {"ROCM_PATH": "/r", "HIPCXX": "/r/bin/amdclang++"}
        )
        tdm = isa_counts.Toolchain(
            "tdm", "cc", "/t+1", {"RCCL_ISA_TDM_ROCM_PATH": "/t+1"}
        )
        g = isa_counts.Golden(os.path.join(tmp, "g.json"), [self.ENTRY])
        script = r"python3 \S+isa_counts.py --update \S+g.json$"
        env = r"^RCCL_BUILD_DIR=\S+ ROCM_PATH=/r HIPCXX=/r/bin/amdclang\+\+ "
        for pair, tdm_env in (
            ((default, tdm), "RCCL_ISA_TDM_ROCM_PATH=/t\\+1 "),
            ((default, default), ""),
        ):
            runner = isa_counts.Runner(isa_counts.Tree(tmp), tmp, 1, pair)
            for tc in pair:
                with self.subTest(tc=tc.name, tdm=tdm_env):
                    result = isa_counts.Result(g, self.ENTRY, tc)
                    cmd = runner.regenerate_command(result)
                    self.assertRegex(cmd, env + tdm_env + script)

    def test_toolchains_from_the_environment(self):
        # The TDM compiler comes from RCCL_ISA_TDM_ROCM_PATH even with HIPCXX set, so a
        # ROCm without one fails the "tdm" entries, without compiling anything.
        tmp = self.tmpdir()
        env = dict(ROCM_PATH=tmp, HIPCXX=sys.executable, RCCL_ISA_TDM_ROCM_PATH="/no")
        with mock.patch.dict(os.environ, env):
            default, tdm = isa_counts.toolchains(isa_counts.Tree(tmp))
        self.assertEqual(default.hipcxx, sys.executable)
        self.assertEqual(default.env, {"ROCM_PATH": tmp, "HIPCXX": sys.executable})
        self.assertIsNone(tdm.hipcxx)
        self.assertEqual(tdm.env, {"RCCL_ISA_TDM_ROCM_PATH": "/no"})
        goldens = isa_counts.golden_files(["tdm_deep_loop_lds_overlap"])
        runner = isa_counts.Runner(isa_counts.Tree(tmp), tmp, 1, (default, tdm))
        runner.tree.problem = lambda: None
        with mock.patch.object(isa_counts, "TDM_REQUIRED", True), mock.patch.object(
            isa_counts.Runner, "_compile", side_effect=AssertionError("compiled")
        ):
            (result,) = runner.run(goldens)
        self.assertEqual(result.status, "fail")
        self.assertIn("no HIP compiler under /no", result.report())
        with mock.patch.dict(os.environ, {"ROCM_PATH": tmp}), mock.patch.dict(
            os.environ, {}
        ) as environ:
            for key in ("HIPCXX", "RCCL_ISA_TDM_ROCM_PATH"):
                environ.pop(key, None)
            default, tdm = isa_counts.toolchains(isa_counts.Tree(tmp))
        self.assertIs(tdm, default)
        self.assertEqual(default.env, {"ROCM_PATH": tmp})

    def fake_rocm(self, version):
        """(root, compiler) of a ROCm install with .info/version, include/hip and bin/amdclang++."""
        root = self.tmpdir()
        for d in (".info", "bin", os.path.join("include", "hip")):
            os.makedirs(os.path.join(root, d))
        with open(os.path.join(root, ".info", "version"), "w") as f:
            f.write(version + "\n")
        cxx = os.path.join(root, "bin", "amdclang++")
        with open(cxx, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(cxx, 0o755)
        return root, cxx

    def configured_tree(self, flags, **conf):
        """A Tree whose configure wrote `flags` and a fat_object_toolchain.txt of `conf`."""
        tree = isa_counts.Tree(self.tmpdir())
        os.makedirs(os.path.dirname(tree.flags_file))
        with open(tree.flags_file, "w") as f:
            f.write("".join(flag + "\n" for flag in flags))
        with open(tree.toolchain_file, "w") as f:
            f.write("".join(f"{k}={v}\n" for k, v in conf.items()))
        return tree

    def default_toolchain(self, tree, **env):
        with mock.patch.dict(os.environ, {}) as environ:
            for key in ("HIPCXX", "ROCM_PATH"):
                environ.pop(key, None)
            environ.update(env)
            return isa_counts.toolchains(tree)[0]

    def test_default_toolchain_is_the_configured_one(self):
        # The ROCm version is CMake's (e.g. EXPLICIT_ROCM_VERSION), not the install's.
        rocm, cxx = self.fake_rocm("9.9.9")
        flags = ["-DROCM_VERSION=70204", f"-I{rocm}/include", "--hip-path=/h"]
        tree = self.configured_tree(
            flags, compiler=cxx, rocm_path=rocm, rocm_version="7.2.4"
        )
        tc = self.default_toolchain(tree)
        self.assertTrue(tc.configured)
        self.assertEqual((tc.hipcxx, tc.key), (cxx, "7.2"))
        self.assertEqual(tree.flags(tc), flags)
        self.assertNotIn(f"--rocm-path={rocm}", tc.command("gfx942"))
        # The printed --update command names the same toolchain, whatever the shell sets.
        self.assertEqual(tc.env, {"HIPCXX": cxx, "ROCM_PATH": rocm})
        self.assertTrue(self.default_toolchain(tree, **tc.env).configured)
        # The same files by another path are the configured toolchain; another driver name is not.
        link = os.path.join(self.tmpdir(), "rocm")
        os.symlink(rocm, link)
        same = {"HIPCXX": os.path.join(link, "bin", "amdclang++"), "ROCM_PATH": link}
        self.assertTrue(self.default_toolchain(tree, **same).configured)
        clang = os.path.join(rocm, "bin", "clang++")
        os.symlink(cxx, clang)
        self.assertFalse(self.default_toolchain(tree, HIPCXX=clang).configured)

    def test_hipcxx_or_rocm_path_brings_its_own_rocm(self):
        old, old_cxx = self.fake_rocm("7.2.4")
        new, new_cxx = self.fake_rocm("10.2.0")
        # Configured through a symlink, as /opt/rocm usually is; CMake may write either path.
        link = os.path.join(self.tmpdir(), "rocm")
        os.symlink(old, link)
        flags = [
            "--hip-path=" + link,
            f"--hip-device-lib-path={link}/amdgcn/bitcode",
            f"-I{link}/include",
            f"-isystem{old}/include/hsa",
            f"-I{old}-src/include",
            "-DROCM_VERSION=70204",
        ]
        tree = self.configured_tree(
            flags, compiler=old_cxx, rocm_path=link, rocm_version="7.2.4"
        )
        moved = [
            f"-I{new}/include",
            f"-isystem{new}/include/hsa",
            f"-I{old}-src/include",
        ]
        for env in ({"HIPCXX": new_cxx}, {"ROCM_PATH": new}):
            with self.subTest(env=env):
                tc = self.default_toolchain(tree, **env)
                self.assertFalse(tc.configured)
                self.assertIsNone(tc.problem)
                self.assertEqual((tc.hipcxx, tc.rocm, tc.key), (new_cxx, new, "10.2"))
                self.assertEqual(tree.flags(tc), moved + ["-DROCM_VERSION=100200"])
                self.assertIn(f"--rocm-path={new}", tc.command("gfx942"))
                self.assertEqual(tc.env, {"HIPCXX": new_cxx, "ROCM_PATH": new})
        # A compiler linked into a ROCm (a test install, say) is in the ROCm it is linked into.
        other, _ = self.fake_rocm("7.3.0")
        cxx = os.path.join(other, "bin", "clang++")
        os.symlink(new_cxx, cxx)
        tc = self.default_toolchain(tree, HIPCXX=cxx)
        self.assertEqual((tc.rocm, tc.key), (other, "7.3"))

    def test_hipcxx_and_rocm_path_of_two_rocms_fail(self):
        # Else one ROCm's counts would be checked against, or recorded as, another's.
        old, old_cxx = self.fake_rocm("7.2.4")
        new, new_cxx = self.fake_rocm("10.2.0")
        tree = self.configured_tree(
            [], compiler=old_cxx, rocm_path=old, rocm_version="7.2.4"
        )
        tree.problem = lambda: None
        for env in (
            {"HIPCXX": new_cxx, "ROCM_PATH": old},
            {"HIPCXX": old_cxx, "ROCM_PATH": new},
        ):
            with self.subTest(env=env):
                tc = self.default_toolchain(tree, **env)
                self.assertRegex(tc.problem, r"^HIPCXX=\S+ is in the ROCm at ")
                runner = isa_counts.Runner(tree, self.tmpdir(), 1, (tc, tc))
                g = isa_counts.Golden(os.path.join(tree.build, "g.json"), [self.ENTRY])
                with mock.patch.object(
                    isa_counts.Runner,
                    "_compile",
                    side_effect=AssertionError("compiled"),
                ):
                    (result,) = runner.run([g])
                self.assertEqual(result.status, "fail")
                self.assertIn(tc.problem, result.report())

    def test_tree_from_an_older_configure_fails(self):
        tree = self.configured_tree(["-O3"])
        os.remove(tree.toolchain_file)
        self.assertIsNone(tree.config())
        status, why = tree.problem()
        self.assertEqual(status, "fail")
        self.assertIn("re-run cmake", why)
        os.remove(tree.flags_file)
        self.assertEqual(tree.problem()[0], "skip")

    def test_device_ir_is_codegened_to_asm(self):
        # ROCm 7's clang writes IR for the -fgpu-rdc -S compile; codegen it as the build does.
        _, cxx = self.fake_rocm("7.2.0")
        with open(cxx, "w") as f:
            f.write(textwrap.dedent("""\
                #!/bin/sh
                prev=
                for a in "$@"; do [ "$prev" = -o ] && out=$a; prev=$a; done
                case " $* " in
                  *" --offload-device-only "*) echo "; ModuleID = 'k.cpp'" > "$out" ;;
                  *) echo "k: ; $*" > "$out" ;;
                esac
                """))
        flags = ["-fgpu-rdc", "-O3", "-mllvm", "-amdgpu-internalize-symbols", "-DX"]
        tree = self.configured_tree(flags)
        tc = isa_counts.Toolchain("default", cxx, None)
        tmp = self.tmpdir()
        runner = isa_counts.Runner(tree, tmp, 1, (tc, tc))
        rc, asm, log = runner._compile((tc, "gfx950", os.path.join(tmp, "k.cpp")))
        self.assertEqual(rc, 0, log)
        codegen = "k: ; -target amdgcn-amd-amdhsa -mcpu=gfx950 -x ir -w -O3 -mllvm"
        self.assertTrue(asm.startswith(codegen), asm)
        self.assertIn("-amdgpu-internalize-symbols -Xclang -disable-llvm-passes", asm)
        self.assertNotIn("-DX", asm)
        self.assertEqual(log.count(cxx), 2)

    def test_stale_nccl_device_header_copy(self):
        tree = isa_counts.Tree(self.tmpdir())
        hipify, copy = tree.headers
        for root in tree.headers:
            os.makedirs(os.path.join(root, "nccl_device", "gin"))
            for name in ("nccl_device.h", os.path.join("nccl_device", "gin", "a.h")):
                with open(os.path.join(root, name), "w") as f:
                    f.write("int a;\n")
        self.assertIsNone(tree.stale_header())
        # Same size and mtime: only the content tells them apart.
        for name in ("nccl_device.h", os.path.join("nccl_device", "gin", "a.h")):
            with self.subTest(name=name):
                path = os.path.join(hipify, name)
                with open(path, "w") as f:
                    f.write("int b;\n")
                stat = os.stat(os.path.join(copy, name))
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                self.assertEqual(tree.stale_header(), os.path.join(copy, name))
                with open(path, "w") as f:
                    f.write("int a;\n")
        os.remove(os.path.join(copy, "nccl_device.h"))
        for path in tree.required:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "a").close()
        status, why = tree.problem()
        self.assertEqual(status, "skip")
        self.assertIn("build copy_nccl_device_headers", why)

    def test_params_override_the_metric_defaults(self):
        self.ENTRY = dict(self.ENTRY, checks={"store_loops": {"max": 0}})
        self.assertEqual(self.run_check(stores=8)[0].status, "fail")
        self.ENTRY["params"] = {"min_loop_stores": 9}
        self.assertEqual(self.run_check(stores=8)[0].status, "ok")
        tmp = self.tmpdir()
        runner = isa_counts.Runner(isa_counts.Tree(tmp), tmp, 1, (None, None))
        tu = {"symk_gensrc": "all_gather"}
        targets = {"symk_gpu_targets": "gfx950"}
        default = runner._source(None, self.ENTRY, tu)
        other = runner._source(None, dict(self.ENTRY, params=targets), tu)
        self.assertNotEqual(os.path.dirname(default), os.path.dirname(other))
        self.assertTrue(
            other.endswith(os.path.join("symk_gensrc.gfx950", "all_gather.cpp"))
        )

    def test_recorded_kernel_that_is_no_longer_measured(self):
        # ReduceScatter_LD_* still matches sum, so only the golden notices avg is gone.
        self.ENTRY = dict(self.ENTRY, kernels=["ncclSymkDevKernel_ReduceScatter_LD_*"])
        sum_, avg = (
            f"ncclSymkDevKernel_ReduceScatter_LD_{r}_f32" for r in ("sum", "avg")
        )
        golden = {"7.2": {"gfx942": {sum_: {"occupancy": 8}, avg: {"occupancy": 8}}}}
        result, _ = self.run_check(golden, kernel=sum_)
        self.assertEqual(result.status, "fail")
        self.assertIn(
            f"gfx942 (ROCm 7.2) {avg}: in the golden, but no", result.report()
        )
        self.assertRegex(result.report(), r"isa_counts.py --update \S+g.json")
        self.assertNotIn(sum_ + ":", result.report())
        result, entry = self.run_check(golden, update=True, kernel=sum_)
        self.assertEqual(result.status, "ok")
        self.assertIn(f"--update removed gfx942 (ROCm 7.2) {avg}", result.report())
        self.assertEqual(entry["golden"]["7.2"]["gfx942"], {sum_: {"occupancy": 8}})

    def test_compile_failure_fails(self):
        # The empty asm of a failed compile matches no kernel and must not pass vacuously.
        golden = {
            "7.2": {"gfx942": {"ncclSymkDevKernel_AllGather_LL": {"occupancy": 8}}}
        }
        result, _ = self.run_check(golden, rc=1)
        self.assertEqual(result.status, "fail")
        self.assertIn("failed to compile:\nerror: boom", result.report())
        self.assertEqual(result.metrics, {})
        # The compile failure explains the missing kernels; they are not listed again.
        self.assertNotIn("in the golden", result.report())

    @mock.patch.object(isa_counts, "REQUIRE_RECORDED", False)
    def test_a_skip_does_not_hide_a_later_failure(self):
        result = self.run_check({"10.2": {}}, stores=8)[0]
        self.assertEqual(result.status, "fail")
        self.assertIn("no golden for ROCm 7.2", result.report())
        self.assertIn("store_loops = 1, expected <= 0", result.report())
        r = isa_counts.Result(None, self.ENTRY, None)
        for status in ("skip", "fail", "skip", "ok"):
            r.add(status, status)
        self.assertEqual(r.status, "fail")

    def test_store_loop_limit_without_a_store_loop_fails(self):
        self.ENTRY = dict(self.ENTRY, checks={"store_loop_max_vmem_loads": {"max": 7}})
        result, _ = self.run_check(stores=7)
        self.assertEqual(result.status, "fail")
        self.assertIn("store_loop_max_vmem_loads = None", result.report())
        self.assertEqual(self.run_check(stores=8)[0].status, "ok")

    @mock.patch.object(isa_counts, "REQUIRE_RECORDED", False)
    def test_missing_golden(self):
        result, _ = self.run_check()
        self.assertEqual(result.status, "fail")
        self.assertIn("nothing recorded yet", result.report())
        other = {"10.2": {"gfx942": {}}}
        result, _ = self.run_check(other)
        self.assertEqual(result.status, "skip")
        self.assertIn("no golden for ROCm 7.2", result.report())

    def test_missing_golden_fails_when_required(self):
        for toolchain in ("default", "tdm"):
            self.ENTRY = dict(GoldenLogicTest.ENTRY, toolchain=toolchain)
            with self.subTest(toolchain=toolchain), mock.patch.object(
                isa_counts, "REQUIRE_RECORDED", True
            ):
                result, _ = self.run_check({"10.2": {"gfx942": {}}})
                self.assertEqual(result.status, "fail")
                self.assertIn(
                    "no golden for ROCm 7.2 and RCCL_ISA_REQUIRE_RECORDED=1",
                    result.report(),
                )
                self.assertRegex(result.report(), r"isa_counts.py --update \S+g.json")

    def test_required_golden_keeps_the_tdm_toolchain_skip(self):
        # Without a TDM ROCm nothing compiles, so there is nothing a golden could check.
        tmp = self.tmpdir()
        g = isa_counts.Golden(
            os.path.join(tmp, "g.json"), [dict(self.ENTRY, toolchain="tdm")]
        )
        tc = isa_counts.Toolchain("tdm", None, tmp)
        runner = isa_counts.Runner(isa_counts.Tree(tmp), tmp, 1, (tc, tc))
        runner.tree.problem = lambda: None
        with mock.patch.object(isa_counts, "REQUIRE_RECORDED", True), mock.patch.object(
            isa_counts, "TDM_REQUIRED", False
        ):
            (result,) = runner.run([g])
        self.assertEqual(result.status, "skip")
        self.assertIn("no TDM toolchain for gfx1250", result.report())

    def test_kernel_that_is_compiled_out_fails(self):
        self.ENTRY = dict(
            self.ENTRY, kernels=["ncclSymkDevKernel_ReduceScatter_TmaLD_*"]
        )
        result, _ = self.run_check({"7.2": {}})
        self.assertEqual(result.status, "fail")
        self.assertIn("compiled out or renamed", result.report())

    def test_asm_path_is_unique_per_source(self):
        tmp = self.tmpdir()
        tc = isa_counts.Toolchain("default", "clang", None)
        runner = isa_counts.Runner(isa_counts.Tree(tmp), tmp, 1, (tc, tc))
        # gensrc:symmetric/all_gather.cpp, symk_gensrc:all_gather and a source: file.
        srcs = [
            os.path.join(
                tmp, "build", "hipify", "gensrc", "symmetric", "all_gather.cpp"
            ),
            os.path.join(tmp, "symk_gensrc", "all_gather.cpp"),
            os.path.join(tmp, "goldens", "all_gather.cpp"),
        ]
        paths = [runner._asm_path(tc, "gfx942", src) for src in srcs]
        self.assertEqual(len(set(paths)), len(srcs))
        self.assertEqual(paths[0], runner._asm_path(tc, "gfx942", srcs[0]))
        self.assertTrue(
            all(os.path.basename(p).startswith("all_gather.cpp.") for p in paths)
        )

    def test_no_golden_entries_fails(self):
        tmp = self.tmpdir()
        empty = os.path.join(tmp, "empty.json")
        with open(empty, "w") as f:
            json.dump({"entries": []}, f)
        for golden_dir in (os.path.join(tmp, "missing"), os.path.join(tmp, "e"), tmp):
            os.makedirs(os.path.join(tmp, "e"), exist_ok=True)
            with self.subTest(golden_dir=golden_dir), mock.patch.object(
                isa_counts, "GOLDEN_DIR", golden_dir
            ), self.assertRaisesRegex(SystemExit, "no golden entries"):
                isa_counts.golden_files([])

    def test_matrix_and_format(self):
        entry = dict(self.ENTRY, tu={"symk_gensrc": "rs_{ty}"}, kernels=["K_{ty}"])
        entry["matrix"] = {"ty": ["f32", "f16"]}
        self.assertEqual(
            isa_counts.units(entry)[1], ([{"symk_gensrc": "rs_f16"}], ["K_f16"])
        )
        text = isa_counts.dump_json({"a": {"k": {"occupancy": 7}}, "l": [1, 2]})
        self.assertEqual(
            text, '{\n  "a": {\n    "k": {"occupancy": 7}\n  },\n  "l": [1, 2]\n}'
        )

    def test_validation(self):
        for bad in (
            {"occupancy": "max"},
            {"occupancy": {"floor": 1}},
            {"occupncy": "floor"},
        ):
            with self.subTest(checks=bad), self.assertRaises(ValueError):
                isa_counts.Golden("x.json", [dict(self.ENTRY, checks=bad)])
        for bad in (
            {"min_loop_store": 8},
            {"min_loop_stores": "8"},
            {"symk_gpu_targets": 1},
        ):
            with self.subTest(params=bad), self.assertRaises(ValueError):
                isa_counts.Golden("x.json", [dict(self.ENTRY, params=bad)])
        isa_counts.Golden("x.json", [dict(self.ENTRY, params=dict(isa_counts.PARAMS))])


TREE = isa_counts.Tree()
DEFAULT = isa_counts.toolchains(TREE)[0]


class ToolchainTest(unittest.TestCase):
    """Makes a run without a compiler or tree red: a fully skipped suite exits 0."""

    @unittest.skipIf(ALLOW_SKIP, "RCCL_ISA_TEST_ALLOW_SKIP=1")
    def test_hip_compiler_available(self):
        msg = "no HIP compiler: configure RCCL, or set HIPCXX or ROCM_PATH, or RCCL_ISA_TEST_ALLOW_SKIP=1"
        self.assertIsNotNone(DEFAULT.hipcxx, msg)
        self.assertIsNone(DEFAULT.problem)

    @unittest.skipIf(ALLOW_SKIP, "RCCL_ISA_TEST_ALLOW_SKIP=1")
    def test_hipified_tree_available(self):
        self.assertIsNone(
            TREE.problem(),
            f"no configured, hipified tree under {TREE.build}: configure RCCL and build "
            "copy_nccl_device_headers, or point RCCL_BUILD_DIR at a build that has one",
        )


class GuardTest(unittest.TestCase):
    """One test per golden entry; compiles them all once, in parallel."""

    @classmethod
    def setUpClass(cls):
        runner = isa_counts.Runner(TREE, os.environ.get("RCCL_ISA_TEST_KEEP_DIR"))
        cls.results = {r.name: r for r in runner.run(isa_counts.golden_files([]))}
        for r in cls.results.values():
            for arch, kernels in r.metrics.items():
                for name, m in kernels.items():
                    metrics = isa_counts.format_metrics(m, list(r.entry["checks"]))
                    print(f"{r.name} {arch} {name}: {metrics}")


def _guard_test(name):
    def test(self):
        result = self.results[name]
        if result.status == "skip":
            self.skipTest(result.report())
        if result.status == "fail":
            self.fail(result.report())

    return test


for _golden in isa_counts.golden_files([]):
    for _entry in _golden.entries:
        setattr(GuardTest, f"test_{_entry['name']}", _guard_test(_entry["name"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
