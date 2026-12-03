#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify local/daemon shutdown export and local application exit status."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest


class StatisticsShutdownTest(unittest.TestCase):
    def test_successful_local_launch_exports_complete_statistics(self):
        for reset in (False, True):
            with self.subTest(reset=reset):
                self.check_launch(['reset'] if reset else [])

    def test_successful_daemon_launch_exports_complete_statistics(self):
        for reset in (False, True):
            with self.subTest(reset=reset):
                self.check_launch(['reset'] if reset else [], daemon=True)

    def test_local_exit_status_is_preserved_after_last_descriptor_close(self):
        for descriptor in ('retain', 'close'):
            for exit_status in (0, 7):
                with self.subTest(descriptor=descriptor, exit_status=exit_status):
                    self.check_launch(
                        ['kfd', descriptor, 'fail' if exit_status else 'success'],
                        exit_status=exit_status,
                    )

    def check_launch(self, arguments, *, daemon=False, exit_status=0):
        with tempfile.TemporaryDirectory(prefix='rocjitsu-stats-exit-') as root:
            directory = Path(root)
            config = json.loads(OPTIONS.config.read_text())
            config['statistics'] = {
                'enabled': True,
                'output': {'directory': str(directory / 'statistics')},
            }
            config['plugins'] = {'throughput': {}}
            config['require_all_plugins'] = True
            config_path = directory / 'config.json'
            config_path.write_text(json.dumps(config))
            command = [str(OPTIONS.launcher), '--config', str(config_path)]
            if daemon:
                command.append('--daemon')
            command.extend(['--', str(OPTIONS.fixture)])
            command.extend(arguments)
            # Keep UNIX socket names within sockaddr_un.sun_path even
            # when CTest's build/runtime directory has a long path.
            environment = dict(
                os.environ, ROCJITSU_RUNTIME_DIR=str(directory / 'runtime')
            )
            launched = subprocess.run(
                command,
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                launched.returncode, exit_status, launched.stdout + launched.stderr
            )
            # Also exercise plugin code and its default sink during late shutdown.
            if arguments[:1] != ['kfd']:
                self.assertIn('rocjitsu.throughput.v2', launched.stderr)
            sources = list((directory / 'statistics').glob('*.jsonl'))
            self.assertEqual(len(sources), 1)
            database = directory / 'statistics.sqlite'
            converted = subprocess.run(
                [
                    sys.executable,
                    str(OPTIONS.converter),
                    str(sources[0]),
                    '--sqlite',
                    str(database),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(
                converted.returncode, 0, converted.stdout + converted.stderr
            )
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(
                    connection.execute('SELECT complete FROM runs').fetchall(),
                    [(int(exit_status == 0),)],
                )
                self.assertGreater(
                    connection.execute('SELECT count(*) FROM samples').fetchone()[0],
                    0,
                )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('launcher', 'fixture', 'config', 'converter'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    OPTIONS, arguments = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *arguments])
