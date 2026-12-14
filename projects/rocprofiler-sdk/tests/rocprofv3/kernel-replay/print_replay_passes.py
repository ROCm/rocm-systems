#!/usr/bin/env python3

# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Print the counters that each replay pass collected, from rocprofv3 output.

    print_replay_passes.py [--rocpd RESULTS.db] [--rocpd-query] [--json RESULTS.json]
                           [--csv COUNTER_COLLECTION.csv] [--csv-lines N]

--rocpd prints rows of the pmc_events and counters_collection views of a rocpd
database: the query, the column names, then one row per line with the columns
separated by "|", which is how the sqlite3 command-line shell prints rows with
its -header option.

--rocpd-query also runs the same two queries with "rocpd query" and prints what
it prints. If "rocpd query" cannot run, for example because pandas is not
installed, the script says so and carries on.

--json prints one line for each counter record of a JSON results file.

--csv prints the first lines of a counter_collection.csv file as they are.

The script only prints. A file that does not exist is reported and skipped.
"""

import argparse
import collections
import json
import os
import sqlite3
import subprocess
import sys

# One row per kernel launch, pass and counter. pmc_events has one row for each
# instance of a counter, so the instances are added up.
PMC_EVENTS_QUERY = (
    "SELECT dispatch_id, name, replay_pass, counter_name, SUM(counter_value) AS value "
    "FROM pmc_events GROUP BY dispatch_id, name, replay_pass, counter_name "
    "ORDER BY dispatch_id, replay_pass, counter_name"
)

# One row per kernel launch and counter: the mean over the passes that collected
# the counter.
COUNTERS_COLLECTION_QUERY = (
    "SELECT dispatch_id, kernel_name, counter_name, value "
    "FROM counters_collection ORDER BY dispatch_id, counter_name"
)


def print_query(connection, query):
    cursor = connection.execute(query)
    print(f"query: {query}")
    print("|".join(column[0] for column in cursor.description))
    count = 0
    for row in cursor:
        print("|".join(str(value) for value in row))
        count += 1
    print(f"({count} rows)")
    print()


def print_rocpd(path):
    print(f"rocpd database: {path}")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        print_query(connection, PMC_EVENTS_QUERY)
        print_query(connection, COUNTERS_COLLECTION_QUERY)
    finally:
        connection.close()


def print_rocpd_query(path):
    for query in (PMC_EVENTS_QUERY, COUNTERS_COLLECTION_QUERY):
        print(f'command: rocpd query -i {path} --query "{query}"')
        try:
            result = subprocess.run(
                [sys.executable, "-m", "rocpd", "query", "-i", path, "--query", query],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
                timeout=120,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            print(f"rocpd query did not run: {type(error).__name__}")
            print()
            continue
        if result.returncode != 0:
            print(f"rocpd query did not run: exit code {result.returncode}")
        else:
            print(result.stdout.rstrip("\n"))
        print()


def entries(section):
    if not section:
        return []
    return list(section.values()) if isinstance(section, dict) else section


def counter_names(tool):
    names = {}
    for counter in entries(tool.get("counters")):
        handle = counter.get("id")
        if isinstance(handle, dict):
            handle = handle.get("handle")
        if handle is not None and counter.get("name"):
            names[int(handle)] = counter["name"]
    return names


def kernel_names(tool):
    symbols = tool.get("kernel_symbols")
    if not symbols:
        symbols = tool.get("callback_records", {}).get("kernel_symbols")
    names = {}
    for symbol in entries(symbols):
        name = (
            symbol.get("formatted_kernel_name")
            or symbol.get("demangled_kernel_name")
            or symbol.get("kernel_name")
        )
        if symbol.get("kernel_id") is not None and name:
            names[int(symbol["kernel_id"])] = name
    return names


def print_json(path):
    print(f"JSON results: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        tool = json.load(handle)["rocprofiler-sdk-tool"]
    tool = tool[0] if isinstance(tool, list) else tool

    counter_name = counter_names(tool)
    kernel_name = kernel_names(tool)

    print("dispatch_id|kernel|replay_pass|counters")
    passes = set()
    count = 0
    for record in tool.get("callback_records", {}).get("counter_collection", []):
        info = record["dispatch_data"]["dispatch_info"]
        total = collections.defaultdict(float)
        for sample in record.get("records", []):
            handle = int(sample["counter_id"]["handle"])
            total[counter_name.get(handle, f"counter {handle}")] += float(sample["value"])
        values = " ".join(f"{name}={total[name]:.0f}" for name in sorted(total))
        replay_pass = record.get("replay_pass", 0)
        passes.add(replay_pass)
        print(
            f"{info['dispatch_id']}|{kernel_name.get(int(info['kernel_id']), '?')}"
            f"|{replay_pass}|{values}"
        )
        count += 1
    print(f"({count} counter records)")
    print("replay passes in the file: " + " ".join(str(p) for p in sorted(passes)))
    print()


def print_csv(path, lines):
    print(f"CSV counter collection: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        rows = handle.read().splitlines()
    for row in rows[:lines]:
        print(row)
    print(f"({min(lines, len(rows))} of {len(rows)} lines)")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Print the counters that each replay pass collected"
    )
    parser.add_argument("--rocpd", help="rocpd database written by rocprofv3")
    parser.add_argument(
        "--rocpd-query",
        action="store_true",
        help='also print the rows of --rocpd as "rocpd query" prints them',
    )
    parser.add_argument("--json", help="JSON results file written by rocprofv3")
    parser.add_argument("--csv", help="counter_collection.csv file written by rocprofv3")
    parser.add_argument(
        "--csv-lines",
        type=int,
        default=28,
        help="number of lines of the CSV file to print (default: 28)",
    )
    args = parser.parse_args(argv)

    if args.rocpd is None and args.json is None and args.csv is None:
        parser.error("give --rocpd, --json, --csv, or a combination of them")

    def print_database(name):
        print_rocpd(name)
        if args.rocpd_query:
            print_rocpd_query(name)

    for path, print_file in (
        (args.rocpd, print_database),
        (args.json, print_json),
        (args.csv, lambda name: print_csv(name, args.csv_lines)),
    ):
        if path is None:
            continue
        if not os.path.isfile(path):
            print(f"not found, nothing to print: {path}")
            print()
            continue
        print_file(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
