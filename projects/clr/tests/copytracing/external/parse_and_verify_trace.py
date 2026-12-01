#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Parse and verify rocm_hip copy-tracing LTTng traces.

Reads a CTF trace directory with Python `bt2` if available, else the `babeltrace2` or
`babeltrace` CLI. `--text-file <path>` reads babeltrace text output, and `--self-test` checks
the parser and assertions on a host without LTTng or a GPU.

Contract verified:
  - Provider rocm_hip, keyword ROCM_TRACE_KW_COPY_TIME (0x10 -> `;k4;` on LTTng)
  - Events: sdma_copy_submit, sdma_copy_complete, blit_copy_submit, blit_copy_complete
  - Join key: (vpid, copy_id); does NOT assume *_complete precedes hipStreamSynchronize (P2)
  - SDMA submit & complete carry the exact same nonzero signal handle
  - Direction <-> (src_gpu, dst_gpu, engine_gpu) consistency on every submit
  - Multi-entry units (P3): op_index covers 0..op_count-1 with same copy_id, 1 complete
  - Timestamps (P4/P6): either 0/0 or start_ns > 0 and end_ns >= start_ns
  - Unpaired submits (P5): fail in normal mode; kept strictly separate under --allow-unpaired
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

FLAG_SHARED = 1 << 1
FLAG_PARTIAL = 1 << 2
DIR_H2D, DIR_D2H, DIR_D2D_SAME, DIR_D2D_PEER = 1, 2, 3, 4
KIND_STAGE_IN, KIND_STAGE_OUT = 1, 2

_SUBMIT_COMMON = "copy_id op_index op_count engine_gpu direction bytes src dst src_gpu dst_gpu kind flags"
_COMPLETE = tuple("copy_id signal start_ns end_ns flags".split())
REQUIRED_FIELDS = {
    "sdma_copy_submit": tuple((_SUBMIT_COMMON + " signal engine").split()),
    "sdma_copy_complete": _COMPLETE,
    "blit_copy_submit": tuple((_SUBMIT_COMMON + " ring_va position").split()),
    "blit_copy_complete": _COMPLETE,
}
COPY_EVENTS = set(REQUIRED_FIELDS)

# Per direction: whether (src_gpu, dst_gpu, engine_gpu) is consistent, and its name in errors
DIRECTION_CHECKS = {
    0: ("H2H", lambda s, d, e: True),
    DIR_H2D: ("H2D", lambda s, d, e: s == 0 and d != 0 and e == d),
    DIR_D2H: ("D2H", lambda s, d, e: s != 0 and d == 0 and e == s),
    DIR_D2D_SAME: ("D2D-same", lambda s, d, e: s != 0 and d == s and e == s),
    DIR_D2D_PEER: ("D2D-peer", lambda s, d, e: s != 0 and d != 0 and s != d),
}

# Verification options and their defaults; main() exposes each as --option-name
DEFAULTS = dict(
    mode="expect-copy",
    expect_sdma=False,
    expect_blit=False,
    expect_no_blit=False,
    expect_no_sdma=False,
    expect_blit_d2d_bytes=None,
    expect_sdma_h2d_bytes=None,
    expect_sdma_d2h_bytes=None,
    expect_staged_kinds=False,
    expect_staged_bytes=None,
    expect_multi_entry_shared=False,
    expect_partial_rect=False,
    allow_unpaired=False,
    check_keyword_suffix=True,
    require_nonzero_timestamps=True,
)

_LINE_RE = re.compile(
    r"^\[\d+:\d+:\d+\.\d+\]\s+\([^)]*\)\s+\S+\s+(?P<full_name>\S+?):\s+(?P<blocks>\{.*)$"
)
_FIELD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(0x[0-9a-fA-F]+|-?\d+)")


@dataclass
class TraceEvent:
    seq: int
    raw_name: str
    base_name: str
    suffix: str
    vpid: int
    fields: Dict[str, int] = field(default_factory=dict)


def split_event_name(full_name: str) -> Tuple[str, str, str]:
    """Return (provider, base_name, suffix_starting_with_semicolon)."""
    if ":" not in full_name:
        return "", full_name, ""
    provider, rest = full_name.split(":", 1)
    base, sep, keywords = rest.partition(";")
    return provider, base, sep + keywords


def parse_brace_blocks(blocks_str: str) -> List[Dict[str, int]]:
    """Extract top-level `{ k = v, ... }` dicts from a babeltrace text line."""
    blocks: List[Dict[str, int]] = []
    depth = 0
    start = -1
    for idx, ch in enumerate(blocks_str):
        if ch == "{":
            if depth == 0:
                start = idx + 1
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                chunk = blocks_str[start:idx]
                blocks.append({m[1]: int(m[2], 0) for m in _FIELD_RE.finditer(chunk)})
                start = -1
    return blocks


def make_event(
    seq: int, full_name: str, vpid: int, fields: Dict[str, int]
) -> Optional[TraceEvent]:
    provider, base_name, suffix = split_event_name(full_name)
    if provider != "rocm_hip":
        return None
    return TraceEvent(seq, full_name, base_name, suffix, vpid, fields)


def parse_babeltrace_text(text: str) -> List[TraceEvent]:
    events: List[TraceEvent] = []
    for line in text.splitlines():
        m = _LINE_RE.match(line.strip())
        if not m:
            continue
        blocks = parse_brace_blocks(m.group("blocks"))
        if not blocks:
            continue
        vpid = next((b["vpid"] for b in blocks[:-1] if "vpid" in b), 0)
        ev = make_event(len(events), m.group("full_name"), vpid, blocks[-1])
        if ev is not None:
            events.append(ev)
    return events


def read_trace_bt2(trace_dir: str) -> Optional[List[TraceEvent]]:
    try:
        import bt2  # type: ignore
    except ImportError:
        return None

    events: List[TraceEvent] = []
    for msg in bt2.TraceCollectionMessageIterator(trace_dir):
        if type(msg) is not bt2._EventMessageConst:
            continue
        ev = msg.event
        ctx = ev.common_context_field
        vpid = int(ctx["vpid"]) if ctx is not None and "vpid" in ctx else 0
        fields: Dict[str, int] = {}
        for k in ev.payload_field or []:
            try:
                fields[str(k)] = int(ev.payload_field[k])
            except (TypeError, ValueError):
                pass
        parsed = make_event(len(events), str(ev.name), vpid, fields)
        if parsed is not None:
            events.append(parsed)
    return events


def read_trace_cli(trace_dir: str) -> List[TraceEvent]:
    tool = shutil.which("babeltrace2") or shutil.which("babeltrace")
    if tool is None:
        raise RuntimeError(
            "Neither Python bt2 nor 'babeltrace2'/'babeltrace' CLI is installed; "
            "cannot read LTTng trace."
        )
    proc = subprocess.run(
        [tool, trace_dir], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{tool} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return parse_babeltrace_text(proc.stdout)


def load_events(
    trace_dir: Optional[str], text_file: Optional[str]
) -> Tuple[List[TraceEvent], str]:
    if text_file is not None:
        with open(text_file, "r", encoding="utf-8") as fh:
            return parse_babeltrace_text(fh.read()), f"text:{text_file}"
    assert trace_dir is not None
    bt2_events = read_trace_bt2(trace_dir)
    if bt2_events is not None:
        return bt2_events, "python-bt2"
    return read_trace_cli(trace_dir), "babeltrace-cli"


def validate_direction_and_gpus(ev: TraceEvent, errors: List[str]) -> None:
    f = ev.fields
    d, cid = f["direction"], f["copy_id"]
    if d not in DIRECTION_CHECKS:
        errors.append(f"{ev.base_name} copy_id={cid} invalid direction={d}")
        return
    if f["kind"] not in (0, KIND_STAGE_IN, KIND_STAGE_OUT):
        errors.append(f"{ev.base_name} copy_id={cid} invalid kind={f['kind']}")
    if f["bytes"] <= 0:
        errors.append(f"{ev.base_name} copy_id={cid} non-positive bytes={f['bytes']}")
    name, consistent = DIRECTION_CHECKS[d]
    if not consistent(f["src_gpu"], f["dst_gpu"], f["engine_gpu"]):
        errors.append(
            f"{ev.base_name} copy_id={cid} {name} gpu mismatch: src_gpu={f['src_gpu']} "
            f"dst_gpu={f['dst_gpu']} engine_gpu={f['engine_gpu']}"
        )


def check_complete_times(ev: TraceEvent, errors: List[str]) -> bool:
    """Checks a complete's times; returns whether they are nonzero and valid."""
    start_ns, end_ns, cid = (
        ev.fields["start_ns"],
        ev.fields["end_ns"],
        ev.fields["copy_id"],
    )
    if start_ns == 0 and end_ns == 0:
        return False
    if start_ns == 0 or end_ns == 0:
        errors.append(
            f"{ev.base_name} copy_id={cid} has half-zero timestamps: "
            f"start_ns={start_ns}, end_ns={end_ns}"
        )
    elif end_ns < start_ns:
        errors.append(
            f"{ev.base_name} copy_id={cid} reversed timestamps: "
            f"start_ns={start_ns} > end_ns={end_ns}"
        )
    else:
        return True
    return False


def verify_events(
    events: List[TraceEvent], **options
) -> Tuple[bool, List[str], List[str]]:
    o = {**DEFAULTS, **options}
    errors: List[str] = []
    notes: List[str] = []
    copy_events = [e for e in events if e.base_name in COPY_EVENTS]

    if o["mode"] == "expect-none":
        if copy_events:
            errors.append(
                f"Expected 0 copy events in mode=expect-none, found {len(copy_events)} "
                f"(first: {copy_events[0].raw_name})"
            )
        else:
            notes.append("Verified 0 copy events emitted.")
        return not errors, errors, notes

    # Last hipStreamSynchronize_exit (informational only; P2 allows later completes).
    sync_seqs = [e.seq for e in events if e.base_name == "hipStreamSynchronize_exit"]
    last_sync_seq = sync_seqs[-1] if sync_seqs else None

    submits: Dict[Tuple[int, int], List[TraceEvent]] = defaultdict(list)
    completes: Dict[Tuple[int, int], List[TraceEvent]] = defaultdict(list)
    count: Dict[str, int] = defaultdict(
        int
    )  # per event name, and nonzero_ts per engine
    zero_ts_completes = 0
    post_sync_completes = 0

    for ev in copy_events:
        if o["check_keyword_suffix"] and ";k4" not in ev.suffix:
            errors.append(
                f"Event {ev.raw_name} missing ROCM_TRACE_KW_COPY_TIME suffix ';k4' (got '{ev.suffix}')"
            )
        missing = [k for k in REQUIRED_FIELDS[ev.base_name] if k not in ev.fields]
        if missing:
            errors.append(
                f"Event {ev.raw_name} (seq={ev.seq}) missing required fields: {missing}"
            )
            continue
        copy_id = ev.fields["copy_id"]
        if copy_id == 0:
            errors.append(f"Event {ev.raw_name} (seq={ev.seq}) has copy_id == 0")
        key = (ev.vpid, copy_id)
        count[ev.base_name] += 1
        if ev.base_name == "sdma_copy_submit":
            submits[key].append(ev)
            if ev.fields["engine"] not in (1, 2):
                errors.append(
                    f"sdma_copy_submit copy_id={copy_id} unexpected engine={ev.fields['engine']}"
                )
            if ev.fields["signal"] == 0:
                errors.append(f"sdma_copy_submit copy_id={copy_id} has signal == 0")
            validate_direction_and_gpus(ev, errors)
        elif ev.base_name == "blit_copy_submit":
            submits[key].append(ev)
            if ev.fields["ring_va"] == 0:
                errors.append(f"blit_copy_submit copy_id={copy_id} has ring_va == 0")
            validate_direction_and_gpus(ev, errors)
        else:
            completes[key].append(ev)
            if ev.fields["signal"] == 0:
                errors.append(f"{ev.base_name} copy_id={copy_id} has signal == 0")
            if last_sync_seq is not None and ev.seq > last_sync_seq:
                post_sync_completes += 1
            if ev.fields["start_ns"] == 0 and ev.fields["end_ns"] == 0:
                zero_ts_completes += 1
            elif check_complete_times(ev, errors):
                count[ev.base_name.split("_")[0] + "_nonzero_ts"] += 1

    # Per-unit pairing, signal consistency, and workload-specific checks.
    unpaired_submits: List[Tuple[int, int, str, int]] = []
    multi_entry_units = 0
    multi_entry_shared_units = 0
    partial_sdma_units = 0
    saw = set()
    # (flag, submit event, direction, kind, expected bytes) of the paired submits to look for
    wanted = [
        (
            "blit_d2d",
            "blit_copy_submit",
            DIR_D2D_SAME,
            None,
            o["expect_blit_d2d_bytes"],
        ),
        ("sdma_h2d", "sdma_copy_submit", DIR_H2D, None, o["expect_sdma_h2d_bytes"]),
        ("sdma_d2h", "sdma_copy_submit", DIR_D2H, None, o["expect_sdma_d2h_bytes"]),
        ("stage_in", None, DIR_H2D, KIND_STAGE_IN, o["expect_staged_bytes"]),
        ("stage_out", None, DIR_D2H, KIND_STAGE_OUT, o["expect_staged_bytes"]),
    ]

    for key, sub_list in sorted(submits.items()):
        vpid, copy_id = key
        kinds = {e.base_name for e in sub_list}
        if len(kinds) != 1:
            errors.append(
                f"copy_id={copy_id} (vpid={vpid}) mixed submit event types: {kinds}"
            )
            continue
        sub_name = next(iter(kinds))
        expected_complete = sub_name.replace("_submit", "_complete")

        op_counts = {e.fields["op_count"] for e in sub_list}
        op_count = 0
        if len(op_counts) != 1:
            errors.append(
                f"{sub_name} copy_id={copy_id} inconsistent op_count across entries: {op_counts}"
            )
        else:
            op_count = next(iter(op_counts))
            indices = sorted(e.fields["op_index"] for e in sub_list)
            if indices != list(range(op_count)):
                errors.append(
                    f"{sub_name} copy_id={copy_id} op_index mismatch: "
                    f"got {indices}, expected {list(range(op_count))}"
                )
            if op_count > 1:
                multi_entry_units += 1

        comp_list = completes.get(key, [])
        if not comp_list:
            unpaired_submits.append((vpid, copy_id, sub_name, len(sub_list)))
            continue
        if len(comp_list) > 1:
            errors.append(
                f"copy_id={copy_id} (vpid={vpid}) has {len(comp_list)} complete events "
                "(expected 1; possible P1 double-emit)"
            )
            continue
        comp = comp_list[0]
        if comp.base_name != expected_complete:
            errors.append(
                f"copy_id={copy_id} submit={sub_name} paired with wrong complete={comp.base_name}"
            )
            continue

        # SDMA submit and complete must carry the exact same signal handle.
        comp_sig = comp.fields["signal"]
        for s in sub_list:
            if sub_name == "sdma_copy_submit" and s.fields["signal"] != comp_sig:
                errors.append(
                    f"sdma copy_id={copy_id} signal mismatch: "
                    f"submit=0x{s.fields['signal']:x} != complete=0x{comp_sig:x}"
                )
        if op_count > 1 and comp.fields["flags"] & FLAG_SHARED:
            multi_entry_shared_units += 1
        if sub_name == "sdma_copy_submit" and comp.fields["flags"] & FLAG_PARTIAL:
            partial_sdma_units += 1

        for s in sub_list:
            f = s.fields
            for flag, event, direction, kind, nbytes in wanted:
                if (
                    (event is None or event == sub_name)
                    and f["direction"] == direction
                    and (kind is None or f["kind"] == kind)
                    and (nbytes is None or f["bytes"] == nbytes)
                    and (kind is not None or nbytes is not None)
                ):
                    saw.add(flag)

    for key, comp_list in sorted(completes.items()):
        if key not in submits:
            errors.append(
                f"Orphan {comp_list[0].base_name} with no matching submit: vpid={key[0]}, copy_id={key[1]}"
            )

    if unpaired_submits:
        summary = ", ".join(
            f"(vpid={v}, copy_id={cid}, {nm}, entries={n})"
            for v, cid, nm, n in unpaired_submits
        )
        msg = f"Unpaired submits ({len(unpaired_submits)}): {summary}"
        if o["allow_unpaired"]:
            notes.append(msg + " [allowed by --allow-unpaired; outcome unknown per P5]")
        else:
            errors.append(msg)

    def found(engine: str) -> Tuple[int, int, str]:
        nsub, ncomp = count[f"{engine}_copy_submit"], count[f"{engine}_copy_complete"]
        return nsub, ncomp, f"found {engine}_submit={nsub}, {engine}_complete={ncomp}"

    for check, engine in (
        ("expect", "sdma"),
        ("expect", "blit"),
        ("no", "blit"),
        ("no", "sdma"),
    ):
        nsub, ncomp, msg = found(engine)
        if check == "expect" and o[f"expect_{engine}"] and (nsub == 0 or ncomp == 0):
            errors.append(f"Expected {engine.upper()} copy events, {msg}")
        if check == "no" and o[f"expect_no_{engine}"] and (nsub > 0 or ncomp > 0):
            errors.append(f"Expected 0 {engine.upper()} copy events, {msg}")
    for flag, event, label in (
        ("blit_d2d", "blit_copy", "direction=D2D_SAME(3)"),
        ("sdma_h2d", "sdma_copy", "direction=H2D(1)"),
        ("sdma_d2h", "sdma_copy", "direction=D2H(2)"),
    ):
        nbytes = o[f"expect_{flag}_bytes"]
        if nbytes is not None and flag not in saw:
            errors.append(
                f"Expected a paired {event} unit with {label} and bytes={nbytes}"
            )
    if o["expect_staged_kinds"]:
        staged = (
            f" and bytes={o['expect_staged_bytes']}" if o["expect_staged_bytes"] else ""
        )
        if "stage_in" not in saw:
            errors.append(f"Expected a paired H2D submit with kind=STAGE_IN(1){staged}")
        if "stage_out" not in saw:
            errors.append(
                f"Expected a paired D2H submit with kind=STAGE_OUT(2){staged}"
            )
    if o["expect_multi_entry_shared"] and multi_entry_shared_units == 0:
        errors.append(
            "Expected at least one paired multi-entry unit (op_count > 1) with SHARED flag on "
            f"complete (found multi_entry_units={multi_entry_units}, "
            f"with_shared={multi_entry_shared_units})"
        )
    if o["expect_partial_rect"] and partial_sdma_units == 0:
        errors.append(
            "Expected at least one paired sdma_copy_complete with PARTIAL flag (row fallback)"
        )
    for engine in ("sdma", "blit"):
        if o["require_nonzero_timestamps"] and o[f"expect_{engine}"]:
            if count[f"{engine}_nonzero_ts"] == 0:
                errors.append(
                    f"Expected at least one nonzero {engine.upper()} timestamp "
                    "(start_ns > 0, end_ns >= start_ns)"
                )

    notes.append(
        f"Summary: sdma_submit={count['sdma_copy_submit']} sdma_complete="
        f"{count['sdma_copy_complete']} (nonzero_ts={count['sdma_nonzero_ts']}), "
        f"blit_submit={count['blit_copy_submit']} blit_complete={count['blit_copy_complete']} "
        f"(nonzero_ts={count['blit_nonzero_ts']}), zero_ts_completes={zero_ts_completes}, "
        f"multi_entry_units={multi_entry_units} (shared={multi_entry_shared_units}), "
        f"partial_sdma={partial_sdma_units}, unpaired_submits={len(unpaired_submits)}, "
        f"post_sync_completes={post_sync_completes}"
    )
    return not errors, errors, notes


# Synthetic babeltrace2 payloads for the self-test, one event per line; "#" lines are comments.
SELF_TEST_EVENTS = """\
# 4 MiB H2D SDMA direct
sdma_copy_submit;k4; copy_id = 1, op_index = 0, op_count = 1, signal = 0x1001, engine = 1, engine_gpu = 500, direction = 1, bytes = 4194304, src = 0x1000, dst = 0x2000, src_gpu = 0, dst_gpu = 500, kind = 0, flags = 1
# 2-entry BLIT D2D shader batch (SHARED on complete)
blit_copy_submit;k4; copy_id = 2, op_index = 0, op_count = 2, engine_gpu = 500, direction = 3, bytes = 16777216, src = 0x2000, dst = 0x3000, src_gpu = 500, dst_gpu = 500, kind = 0, flags = 1, ring_va = 0x7f001000, position = 10
blit_copy_submit;k4; copy_id = 2, op_index = 1, op_count = 2, engine_gpu = 500, direction = 3, bytes = 2048, src = 0x2400, dst = 0x3400, src_gpu = 500, dst_gpu = 500, kind = 0, flags = 1, ring_va = 0x7f001000, position = 10
# Staged H2D (kind=1) and Staged D2H (kind=2) of 49152 bytes
sdma_copy_submit;k4; copy_id = 3, op_index = 0, op_count = 1, signal = 0x1003, engine = 2, engine_gpu = 500, direction = 1, bytes = 49152, src = 0x3000, dst = 0x4000, src_gpu = 0, dst_gpu = 500, kind = 1, flags = 1
sdma_copy_submit;k4; copy_id = 4, op_index = 0, op_count = 1, signal = 0x1004, engine = 2, engine_gpu = 500, direction = 2, bytes = 49152, src = 0x4000, dst = 0x5000, src_gpu = 500, dst_gpu = 0, kind = 2, flags = 1
hipStreamSynchronize_exit;k0; result = 0, exception = 0
# Completes arrive AFTER hipStreamSynchronize_exit (P2: must be accepted!)
sdma_copy_complete;k4; copy_id = 1, signal = 0x1001, start_ns = 100000, end_ns = 105000, flags = 0
blit_copy_complete;k4; copy_id = 2, signal = 0x1002, start_ns = 200000, end_ns = 200000, flags = 2
sdma_copy_complete;k4; copy_id = 3, signal = 0x1003, start_ns = 0, end_ns = 0, flags = 4
sdma_copy_complete;k4; copy_id = 4, signal = 0x1004, start_ns = 300000, end_ns = 301000, flags = 0
"""

# Edits of the self-test trace that must fail: what | replaced by | option set | error substring
SELF_TEST_NEGATIVES = """\
copy_id = 1, signal = 0x1001, start_ns | copy_id = 1, signal = 0x9999, start_ns | | signal mismatch
src_gpu = 0, dst_gpu = 500, kind = 0 | src_gpu = 500, dst_gpu = 500, kind = 0 | | H2D gpu mismatch
end_ns = 200000, flags = 2 | end_ns = 200000, flags = 0 | expect_multi_entry_shared | SHARED flag
kind = 2, flags = 1 | kind = 0, flags = 1 | expect_staged_kinds | STAGE_OUT
end_ns = 105000 | end_ns = 99999 | | reversed timestamps
"""


def run_self_test() -> int:
    """Host-only self-test of the parser and verifier on synthetic babeltrace2 output."""
    events = [e for e in SELF_TEST_EVENTS.splitlines() if not e.startswith("#")]
    good_trace = "\n".join(
        f"[10:00:00.{i:09d}] (+0.000001000) h rocm_hip:{e.split(' ', 1)[0]}: "
        f"{{ cpu_id = 0 }}, {{ vpid = 42, vtid = 42 }}, {{ {e.split(' ', 1)[1]} }}"
        for i, e in enumerate(events, start=1)
    )

    def verify(text: str, **options):
        return verify_events(parse_babeltrace_text(text), **options)

    ok, errs, notes = verify(
        good_trace,
        expect_sdma=True,
        expect_blit=True,
        expect_sdma_h2d_bytes=4194304,
        expect_blit_d2d_bytes=16777216,
        expect_staged_kinds=True,
        expect_staged_bytes=49152,
        expect_multi_entry_shared=True,
        expect_partial_rect=True,
    )
    assert ok, f"good_trace failed: {errs}"
    assert "multi_entry_units=1 (shared=1)" in notes[-1], notes
    assert "partial_sdma=1" in notes[-1], notes
    assert "post_sync_completes=4" in notes[-1], notes

    for row in SELF_TEST_NEGATIVES.splitlines():
        old, new, option, expected = (c.strip() for c in row.split("|"))
        ok, errs, _ = verify(
            good_trace.replace(old, new), **({option: True} if option else {})
        )
        assert not ok and any(expected in e for e in errs), (row, errs)

    # Unpaired submit must fail by default and be explicitly reported when allowed (P5)
    unpaired = "\n".join(good_trace.splitlines()[:-1])
    ok, errs, _ = verify(unpaired)
    assert not ok and any("Unpaired submits (1)" in e for e in errs), errs
    ok2, errs2, notes2 = verify(unpaired, allow_unpaired=True)
    assert ok2 and any("Unpaired submits (1)" in n for n in notes2), (errs2, notes2)

    # Duplicate complete must fail (P1)
    ok, errs, _ = verify(good_trace + "\n" + good_trace.splitlines()[6])
    assert not ok and any("2 complete events" in e for e in errs), errs

    # expect-none rejects copy events and passes empty trace
    assert verify("", mode="expect-none")[0]
    assert not verify(good_trace, mode="expect-none")[0]

    print("parse_and_verify_trace.py --self-test: ALL PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify rocm_hip copy-tracing LTTng traces"
    )
    ap.add_argument("trace_dir", nargs="?", help="Path to LTTng trace directory")
    ap.add_argument(
        "--text-file", help="Parse pre-dumped babeltrace text output instead"
    )
    ap.add_argument(
        "--mode", choices=("expect-copy", "expect-none"), default="expect-copy"
    )
    for name, default in DEFAULTS.items():
        if name in ("mode", "check_keyword_suffix", "require_nonzero_timestamps"):
            continue
        flag = "--" + name.replace("_", "-")
        if default is None:
            ap.add_argument(flag, type=int, default=None)
        else:
            ap.add_argument(flag, action="store_true")
    ap.add_argument("--no-keyword-check", action="store_true")
    ap.add_argument("--allow-zero-timestamps", action="store_true")
    ap.add_argument(
        "--self-test", action="store_true", help="Run host-only parser self-test"
    )
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.trace_dir and not args.text_file:
        ap.error("provide trace_dir or --text-file (or --self-test)")
    try:
        events, backend = load_events(args.trace_dir, args.text_file)
    except Exception as exc:
        print(f"ERROR loading trace: {exc}", file=sys.stderr)
        return 1

    print(f"Loaded {len(events)} rocm_hip event(s) via {backend}")
    options = {k: getattr(args, k) for k in DEFAULTS if hasattr(args, k)}
    options["check_keyword_suffix"] = not args.no_keyword_check
    options["require_nonzero_timestamps"] = not args.allow_zero_timestamps
    ok, errors, notes = verify_events(events, **options)
    for n in notes:
        print(f"  {n}")
    for e in errors:
        print(f"  FAIL: {e}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
