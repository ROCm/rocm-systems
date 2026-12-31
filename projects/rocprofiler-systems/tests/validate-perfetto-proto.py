#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import argparse
import atexit
import os
import sys
import time
from collections import defaultdict

from perfetto.trace_processor import TraceProcessor, TraceProcessorConfig

# Override for hosts where the staged binary cannot run, e.g. a GLIBC too old
TRACE_PROCESSOR_SHELL_ENV = "ROCPROFSYS_TRACE_PROC_SHELL"

# The build stages a pinned trace_processor_shell next to this script
STAGED_TRACE_PROCESSOR_SHELL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "trace_processor_shell"
)

# Perfetto's 2s default cannot cover a shell it downloads inside the load window.
# Both paths together must stay under the 120s timeout in rocprofsys/validators.py.
LOCAL_LOAD_TIMEOUT = 5
DOWNLOAD_LOAD_TIMEOUT = 20

# perfetto.protos.BuiltinClock value of CLOCK_REALTIME
BUILTIN_CLOCK_REALTIME = 1


def resolve_trace_processor_shell(bin_path=None):
    """Return the trace_processor_shell to use, or None to let perfetto fetch one.

    Precedence: the ``-t`` argument, then ``$ROCPROFSYS_TRACE_PROC_SHELL``, then
    the binary staged alongside this script by the build.
    """

    def usable(path):
        return path and os.path.isfile(path) and os.access(path, os.X_OK)

    requested = [
        (bin_path, "-t"),
        (os.environ.get(TRACE_PROCESSOR_SHELL_ENV), f"${TRACE_PROCESSOR_SHELL_ENV}"),
    ]

    for path, origin in requested:
        if not path:
            continue
        if usable(path):
            print(f"trace_processor path ({origin}): {path}")
            return path
        print(f"Ignoring trace_processor path from {origin}: {path} is not executable")

    if usable(STAGED_TRACE_PROCESSOR_SHELL):
        print(f"trace_processor path (staged): {STAGED_TRACE_PROCESSOR_SHELL}")
        return STAGED_TRACE_PROCESSOR_SHELL

    print("trace_processor path: none staged, perfetto will download one on demand")
    return None


def _construct_trace_processor(inp, bin_path, load_timeout, max_retries, retry_wait):
    """Construct a TraceProcessor, retrying transient startup failures."""

    for attempt in range(max_retries + 1):
        # Not verbose: the shell would inherit this process's stderr and, if it
        # outlives a failed attempt, hold that pipe open until the caller's
        # timeout. Perfetto reports the shell's output in the exception since 0.11.
        config = TraceProcessorConfig()
        # load_timeout does not exist before perfetto 0.11
        if hasattr(config, "load_timeout"):
            config.load_timeout = load_timeout + attempt
        if bin_path and hasattr(config, "bin_path"):
            config.bin_path = bin_path

        try:
            return TraceProcessor(trace=inp, config=config)
        except Exception as ex:
            if attempt >= max_retries:
                raise

            wait = retry_wait * (attempt + 1)
            sys.stderr.write(
                f"{ex}\nRetrying trace processor construction after {wait} seconds...\n"
            )
            sys.stderr.flush()
            time.sleep(wait)


def load_trace(inp, max_retries=1, retry_wait=1, bin_path=None):
    """Occasionally connecting to the trace processor fails with HTTP errors
    so this function tries to reduce spurious test failures"""

    bin_path = resolve_trace_processor_shell(bin_path)

    if bin_path is not None:
        try:
            return _construct_trace_processor(
                inp, bin_path, LOCAL_LOAD_TIMEOUT, max_retries, retry_wait
            )
        except Exception as ex:
            sys.stderr.write(f"{ex}\n")
            sys.stderr.flush()
            # Letting perfetto resolve its own shell is what ran before the build
            # staged one. Keeping it as a fallback means a host that cannot run the
            # staged binary, e.g. one whose GLIBC is too old, still validates. On
            # stdout because a run that then passes reports stdout only, and the
            # path resolved above would otherwise be the only thing in the log.
            print(
                f"{bin_path} could not serve the trace, falling back to a "
                "trace_processor_shell downloaded by perfetto"
            )

    return _construct_trace_processor(
        inp, None, DOWNLOAD_LOAD_TIMEOUT, max_retries, retry_wait
    )


def validate_perfetto(data, labels, counts, depths, useSubstringForLabels=False):
    """
    Validates the given perfetto data against expected labels, counts, and depths.

    Args:
        data (list of dict): A list of dictionaries where each dictionary contains
            'label' (str), 'count' (int), and 'depth' (int) keys.
        labels (list of str): A list of expected labels.
        counts (list of int): A list of expected counts corresponding to the labels.
        depths (list of int): A list of expected depths corresponding to the labels.
        useSubstringForLabels (bool): If True, checks if the label in data contains
            the expected label as a substring. If False, checks for exact matches.
    Raises:
        RuntimeError: If any of the labels, counts, or depths in the data do not match
            the expected values.
    """

    if not data and labels:
        raise RuntimeError("Data is empty but labels are not")

    if len(labels) != len(counts) or len(labels) != len(depths):
        raise RuntimeError(
            "labels, counts, and depths must have the same length "
            f"(got {len(labels)}, {len(counts)}, {len(depths)})"
        )

    expected = [[litr, citr, ditr] for litr, citr, ditr in zip(labels, counts, depths)]

    for ditr, eitr in zip(data, expected):
        _label = ditr["label"]
        _count = ditr["count"]
        _depth = ditr["depth"]

        if useSubstringForLabels:
            if eitr[0] not in _label:
                raise RuntimeError(
                    f"Mismatched label (substring): {_label!r} does not contain {eitr[0]!r}"
                )
        else:
            if _label != eitr[0]:
                raise RuntimeError(
                    f"Mismatched label (exact): {_label!r} vs expected {eitr[0]!r}"
                )

        if _count != eitr[1]:
            raise RuntimeError(f"Mismatched count: {_count} vs. {eitr[1]}")
        if _depth != eitr[2]:
            raise RuntimeError(f"Mismatched depth: {_depth} vs. {eitr[2]}")


def validate_perfetto_by_label(
    data,
    labels,
    counts,
    useSubstringForLabels=False,
):
    """
    Validate slice rows by matching each expected label to trace names (aggregate mode).

    For each expected label, find matching slice rows in ``data`` by label (exact or
    substring). Matching slice counts are summed **across all depths** so stack depth is
    not part of validation. Trace rows whose names do not match any expected label are
    ignored.

    If ``counts`` is empty: require **at least one** matching slice per label (presence).

    If ``counts`` is non-empty: it must parallel ``labels``, and the summed occurrence
    count must equal each expected integer (exact match).

    Slice ``count`` values come from Perfetto aggregation: number of slice records for
    that kernel name at that depth; summing yields total kernel dispatches for that name.
    """
    presence_only = len(counts) == 0
    if not presence_only and len(counts) != len(labels):
        raise RuntimeError(
            "counts must have one entry per label, or be omitted for presence-only mode"
        )

    totals_by_slice_name = defaultdict(int)
    for srow in data:
        totals_by_slice_name[srow["label"]] += srow["count"]

    for i, litr in enumerate(labels):
        if useSubstringForLabels:
            total = sum(cnt for name, cnt in totals_by_slice_name.items() if litr in name)
        else:
            total = totals_by_slice_name.get(litr, 0)

        if presence_only:
            if total < 1:
                raise RuntimeError(f"No slice found for expected label '{litr}'")
            continue

        citr = counts[i]
        if total != citr:
            raise RuntimeError(
                f"Mismatched count for expected label '{litr}': "
                f"got {total}, expected {citr}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-l",
        "--labels",
        nargs="+",
        type=str,
        help="Expected labels. Not to be used with '-s'",
        default=[],
    )
    parser.add_argument(
        "-c", "--counts", nargs="+", type=int, help="Expected counts", default=[]
    )
    parser.add_argument(
        "-d",
        "--depths",
        nargs="+",
        type=int,
        help="Expected depths (positional mode). Omit for aggregate-by-name mode.",
        default=[],
    )
    parser.add_argument(
        "-s",
        "--label-substrings",
        nargs="+",
        type=str,
        help="Expected labels substrings. Not to be used with '-l'",
        default=[],
    )
    parser.add_argument(
        "-m", "--categories", nargs="+", help="Perfetto categories", default=[]
    )
    parser.add_argument(
        "-p", "--print", action="store_true", help="Print the processed perfetto data"
    )
    parser.add_argument("-i", "--input", type=str, help="Input file", required=True)
    parser.add_argument(
        "-t", "--trace_processor_shell", type=str, help="Path of trace_processor_shell"
    )
    parser.add_argument(
        "--key-names",
        type=str,
        help="Require debug args contain a specific key",
        default=[],
        nargs="*",
    )
    parser.add_argument(
        "--key-counts",
        type=int,
        help="Required number of debug args",
        default=[],
        nargs="*",
    )
    parser.add_argument(
        "--counter-names",
        type=str,
        help="Require counter name in the traces, with a positive total",
        default=[],
        nargs="*",
    )
    parser.add_argument(
        "--counter-names-zero",
        type=str,
        help=(
            "Require the counter track to exist, be sampled, and stay zero throughout. "
            "Use where the run deterministically drives a counter to zero, so that a "
            "counter wired to the wrong source is caught rather than passing silently"
        ),
        default=[],
        nargs="*",
    )
    parser.add_argument(
        "--counter-names-present",
        type=str,
        help=(
            "Require the counter track to exist and be sampled, whatever its values. "
            "Use for counters that are legitimately zero in some environments"
        ),
        default=[],
        nargs="*",
    )
    parser.add_argument(
        "--check-counter-pairing",
        action="store_true",
        help="Verify each counter track has paired start/end entries (even count, last value is 0)",
    )

    args = parser.parse_args()

    # check for mutually exclusive arguments
    if args.labels and args.label_substrings:
        raise RuntimeError(
            "Cannot specify both expected labels and expected label substrings"
        )

    labels = args.labels if args.labels else args.label_substrings
    aggregate_by_name = not args.depths

    if labels:
        if aggregate_by_name:
            count_mode = "presence-only" if not args.counts else "exact counts per label"
            print(
                "Perfetto slice validation mode: aggregate-by-name "
                f"(sum counts across depths, ignore unmatched slices, {count_mode})"
            )
            if args.counts and len(args.counts) != len(labels):
                raise RuntimeError(
                    "With -d omitted, provide no -c (presence-only) or one count per label"
                )
        else:
            print(
                "Perfetto slice validation mode: positional "
                "(match label, count, and depth per trace row, in order)"
            )
            if len(labels) != len(args.counts) or len(labels) != len(args.depths):
                raise RuntimeError(
                    "The same number of labels, counts, and depths must be specified "
                    "when -d is provided"
                )

    if (args.key_names or args.key_counts) and len(args.key_names) != len(
        args.key_counts
    ):
        raise RuntimeError(
            "--key-names and --key-counts must have the same number of entries"
        )

    tp = load_trace(args.input, bin_path=args.trace_processor_shell)

    # Every TraceProcessor owns a trace_processor_shell serving the parsed trace
    # over HTTP. Closing it here keeps failed runs from leaving shells behind.
    atexit.register(tp.close)

    pdata = {}
    # get data from perfetto
    qr_it = tp.query("SELECT name, depth, category FROM slice")
    # loop over data rows from perfetto
    for row in qr_it:
        if args.categories and row.category not in args.categories:
            continue
        if row.name not in pdata:
            pdata[row.name] = {}
        if row.depth not in pdata[row.name]:
            pdata[row.name][row.depth] = 0
        # accumulate the call-count per name and per depth
        pdata[row.name][row.depth] += 1

    perfetto_data = []
    for name, itr in pdata.items():
        for depth, count in itr.items():
            _e = {}
            _e["label"] = name
            _e["count"] = count
            _e["depth"] = depth
            perfetto_data.append(_e)

    # demo display of data
    if args.print:
        print(f"Printing Perfetto Data {args.categories}")
        for itr in perfetto_data:
            n = 0 if itr["depth"] < 2 else itr["depth"] - 1
            lbl = "{}{}{}".format(
                "  " * n, "|_" if itr["depth"] > 0 else "", itr["label"]
            )
            print("| {:40} | {:6} | {:6} |".format(lbl, itr["count"], itr["depth"]))

    ret = 0
    try:
        use_substrings = bool(args.label_substrings)
        if labels:
            if aggregate_by_name:
                validate_perfetto_by_label(
                    perfetto_data,
                    labels,
                    args.counts,
                    useSubstringForLabels=use_substrings,
                )
            else:
                validate_perfetto(
                    perfetto_data,
                    labels,
                    args.counts,
                    args.depths,
                    useSubstringForLabels=use_substrings,
                )

    except RuntimeError as e:
        print(f"Fail: {e}")
        ret = 1

    # Perfetto aligns traces from different nodes through the wall clock, so every
    # trace must pair its trace clock with REALTIME in a ClockSnapshot. It must be the
    # first snapshot: Perfetto ignores the pair for alignment after it has converted a
    # timestamp.
    first_realtime_snapshot = tp.query(
        "SELECT COUNT(*) AS count FROM clock_snapshot "
        f"WHERE snapshot_id = 0 AND clock_id = {BUILTIN_CLOCK_REALTIME}"
    )
    if next(first_realtime_snapshot).count == 0:
        print(
            "Fail: the first clock snapshot of the trace has no REALTIME reading, so "
            "Perfetto cannot align it with traces from other nodes"
        )
        ret = 1

    # Packets without a machine ID land on machine 0, where Perfetto would merge the
    # traces of different nodes onto one machine and one BOOTTIME clock.
    tagged_machines = tp.query("SELECT COUNT(*) AS count FROM machine WHERE raw_id != 0")
    if next(tagged_machines).count == 0:
        print(
            "Fail: the trace has no machine ID, so Perfetto puts it on the same machine "
            "as traces from other nodes"
        )
        ret = 1

    for key_name, key_count in zip(args.key_names, args.key_counts):
        slice_args = tp.query(
            f"select * from slice join args using (arg_set_id) where key='debug.{key_name}'"
        )
        count = 0
        if args.print:
            print(f"{key_name} (expected: {key_count}):")
        for row in slice_args:
            count += 1
            if args.print:
                for key, val in row.__dict__.items():
                    print(f"  - {key:20} :: {val}")
        print(f"Number of entries with {key_name} = {count} (expected: {key_count})")
        if key_count != count:
            ret = 1

    if (
        args.counter_names or args.counter_names_present or args.counter_names_zero
    ) and args.print:
        all_counter_tracks = tp.query(
            "SELECT DISTINCT name FROM counter_track ORDER BY name"
        )
        track_names = [row.name for row in all_counter_tracks]
        print(f"Available counter tracks ({len(track_names)}):")
        for name in track_names:
            print(f"  - {name}")

    for counter_name in args.counter_names:
        if args.print:
            matching_tracks = tp.query(
                f"""SELECT counter_track.name, COUNT(counter.id) AS num_entries,
                  SUM(counter.value) AS sum_value, MIN(counter.value) AS min_value,
                  MAX(counter.value) AS max_value
                  FROM counter_track JOIN counter ON counter.track_id = counter_track.id
                  WHERE counter_track.name LIKE '%{counter_name}%'
                  GROUP BY counter_track.name ORDER BY counter_track.name"""
            )
            track_rows = []
            for row in matching_tracks:
                track_rows.append(row)
                print(
                    f"  Track: {row.name} | entries={row.num_entries} "
                    f"sum={row.sum_value} min={row.min_value} max={row.max_value}"
                )
            if not track_rows:
                print(f"  No counter tracks matching '%{counter_name}%' found in trace")

        sum_counter_values = tp.query(
            f"""SELECT SUM(counter.value) AS total_value FROM counter_track JOIN counter ON
              counter.track_id = counter_track.id WHERE counter_track.name LIKE
              '%{counter_name}%'"""
        )
        total_value = 0

        for row in sum_counter_values:
            total_value = row.total_value if row.total_value is not None else -1

        if args.print:
            print(f"Total value of {counter_name} is {total_value}")

        if total_value <= 0:
            print(f"Fail: Counter {counter_name} is not found in the traces")
            ret = 1

    for counter_name in args.counter_names_zero:
        counter_stats = tp.query(
            f"""SELECT COUNT(counter.id) AS num_entries, MAX(ABS(counter.value)) AS peak
              FROM counter_track JOIN counter ON counter.track_id = counter_track.id
              WHERE counter_track.name LIKE '%{counter_name}%'"""
        )
        num_entries = 0
        peak = 0

        for row in counter_stats:
            num_entries = row.num_entries if row.num_entries is not None else 0
            peak = row.peak if row.peak is not None else 0

        if args.print:
            print(f"Peak value of {counter_name} is {peak} over {num_entries} samples")

        # Presence is checked alongside the value: a misspelled name matches no track,
        # which would otherwise satisfy a zero assertion vacuously.
        if num_entries <= 0:
            print(f"Fail: Counter {counter_name} is not present in the traces")
            ret = 1
        elif peak != 0:
            print(
                f"Fail: Counter {counter_name} is expected to stay zero "
                f"but reached {peak}"
            )
            ret = 1

    for counter_name in args.counter_names_present:
        counter_entries = tp.query(
            f"""SELECT COUNT(counter.id) AS num_entries FROM counter_track JOIN counter ON
              counter.track_id = counter_track.id WHERE counter_track.name LIKE
              '%{counter_name}%'"""
        )
        num_entries = 0

        for row in counter_entries:
            num_entries = row.num_entries if row.num_entries is not None else 0

        if args.print:
            print(f"Number of samples on {counter_name} is {num_entries}")

        if num_entries <= 0:
            print(f"Fail: Counter {counter_name} is not present in the traces")
            ret = 1

    if args.check_counter_pairing and args.counter_names:
        for counter_name in args.counter_names:
            tracks = tp.query(f"""SELECT counter_track.id, counter_track.name,
                  COUNT(counter.id) AS num_entries
                  FROM counter_track JOIN counter ON counter.track_id = counter_track.id
                  WHERE counter_track.name LIKE '%{counter_name}%'
                  GROUP BY counter_track.id""")
            for row in tracks:
                if row.num_entries % 2 != 0:
                    print(
                        f"Fail: Counter track '{row.name}' has {row.num_entries} entries "
                        f"(expected even number for paired start/end)"
                    )
                    ret = 1
                else:
                    last_value = tp.query(f"""SELECT counter.value FROM counter
                          WHERE counter.track_id = {row.id}
                          ORDER BY counter.ts DESC LIMIT 1""")
                    for val_row in last_value:
                        if val_row.value != 0:
                            print(
                                f"Fail: Counter track '{row.name}' last value is "
                                f"{val_row.value} (expected 0 for end marker)"
                            )
                            ret = 1

    if ret == 0:
        print(f"{args.input} validated")
    else:
        print(f"Failure validating {args.input}")

    sys.exit(ret)
