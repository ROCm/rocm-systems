# SPDX-License-Identifier: MIT
"""Exercise the instrumented workload through rocprofv3 and rocpd."""

import argparse
import re
import sqlite3
import subprocess
import tempfile
from pathlib import Path


def main(bin_dir, app, decoder_dir, check_pftrace):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)
        run = subprocess.run(
            [
                bin_dir / "rocprofv3",
                "--att-markers",
                "--att-no-detail",
                "--att-library-path",
                decoder_dir,
                "--att-shader-engine-mask",
                "0",
                "--att-buffer-size",
                str(32 << 20),
                "--hip-runtime-trace",
                "--minimum-output-data",
                "64",
                "-o",
                "test",
                "-d",
                output,
                "--",
                app,
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        expected = re.search(
            r"expected_waves=(\d+) expected_markers=(\d+) expected_data=(\d+)", run.stdout
        )
        assert expected, run.stdout
        waves, markers, words = map(int, expected.groups())
        db = output / "test_results.db"
        with sqlite3.connect(db) as conn:
            counts = conn.execute("""
                SELECT sum((flags & 4) != 0), count(*), sum(length(payload)) / 4, count(timestamp),
                       sum(payload_dropped)
                FROM rocpd_sqtt_marker JOIN rocpd_info_agent a
                    ON a.id = agent_id AND a.guid = rocpd_sqtt_marker.guid
                WHERE a.type = 'GPU'
            """).fetchone()
            assert counts == (waves, markers, words, markers, 0), counts
            payloads = conn.execute(
                "SELECT payload FROM rocpd_sqtt_marker WHERE name='value' GROUP BY payload"
            )
            assert {int.from_bytes(row[0], "little") for row in payloads} == {
                launch * 1000 + i for launch in range(4) for i in range(8)
            }
            assert conn.execute(
                "SELECT count(*) FROM rocpd_kernel_dispatch"
            ).fetchone() == (4,)
            assert conn.execute("SELECT count(*) FROM rocpd_region").fetchone()[0] > 0
            scopes = conn.execute("""
                SELECT name, min(waves), max(waves) FROM rocpd_sqtt_counter GROUP BY name ORDER BY name
            """).fetchall()
            assert [name for name, _, _ in scopes] == ["inner", "outer"]
            assert all(low == 0 and high > 0 for _, low, high in scopes)

        if not check_pftrace:
            return

        for name, flags in (("summary", []), ("waves", ["--sqtt-wave-tracks"])):
            subprocess.run(
                [
                    bin_dir / "rocpd",
                    "convert",
                    "-i",
                    db,
                    "-f",
                    "pftrace",
                    "-d",
                    output,
                    "-o",
                    name,
                    "--perfetto-buffer-size",
                    "65536",
                    *flags,
                ],
                check=True,
            )
            trace = (output / f"{name}_results.pftrace").read_bytes()
            assert b"waves in outer" in trace and b"waves in inner" in trace
            assert (b"Wave slots (SQTT)" in trace) == bool(flags)
            assert (b" SIMD " in trace) == bool(flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin_dir", type=Path)
    parser.add_argument("app", type=Path)
    parser.add_argument("decoder_dir", type=Path)
    parser.add_argument("--check-pftrace", action="store_true")
    main(**vars(parser.parse_args()))
