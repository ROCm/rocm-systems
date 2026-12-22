#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check provider drain and shutdown order in the actual frontends."""

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile


def stop_ready_server(command, environment, directory):
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, 'rb') as reader, os.fdopen(write_fd, 'wb') as writer:
        command.extend(
            ['--vfio-socket', directory / 'vfio.sock', '--vfio-ready-fd', str(write_fd)]
        )
        with subprocess.Popen(command, env=environment, pass_fds=(write_fd,)) as server:
            writer.close()
            try:
                if (
                    not select.select([reader], [], [], 30)[0]
                    or reader.read(1) != b'\x01'
                ):
                    raise RuntimeError('VFIO server did not become ready')
                server.terminate()
                return server.wait(timeout=30)
            finally:
                if server.poll() is None:
                    server.kill()


def check_shutdown(options, arguments, expected_status):
    # Keep runtime and VFIO sockets within sockaddr_un.sun_path.
    with tempfile.TemporaryDirectory(prefix='rj-shutdown-', dir='/tmp') as root:
        directory = Path(root)
        environment = dict(os.environ, ROCJITSU_RUNTIME_DIR=str(directory / 'runtime'))
        log = directory / 'events'
        config = json.loads(options.config.read_text())
        config.pop('statistics', None)
        settings = [{'key': 'path', 'value': str(log)}]
        if options.failed_daemon:
            settings.append({'key': 'fail', 'value': 'true'})
        elif '--daemon' in arguments:
            settings.append({'key': 'delay', 'value': 'true'})
        config['topology']['root']['children'].append(
            {'type': 'test_shutdown_probe', 'name': 'probe', 'config': settings}
        )
        path = directory / 'config.json'
        path.write_text(json.dumps(config))
        command = [options.launcher, '--config', path, *arguments]
        diagnostics = ''
        if options.vfio:
            status = stop_ready_server(command, environment, directory)
        else:
            # The daemon inherits these pipes. Wait for EOF after the client
            # exits before reading the probe log or removing its directory.
            result = subprocess.run(
                command, env=environment, timeout=60, capture_output=True, text=True
            )
            status = result.returncode
            diagnostics = result.stdout + result.stderr
        expected = ['shutdown'] if expected_status else ['drain', 'shutdown']
        events = log.read_text().splitlines() if log.exists() else []
        if (status, events) != (expected_status, expected):
            raise AssertionError(
                f'{command} returned {status} with {events}, '
                f'expected {expected_status} with {expected}\n{diagnostics}'
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launcher', type=Path)
    parser.add_argument('config', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--hip', type=Path)
    mode.add_argument('--vfio', action='store_true')
    mode.add_argument('--failed-daemon', action='store_true')
    options = parser.parse_args()
    if options.hip:
        check_shutdown(options, ['--', options.hip], 0)
        check_shutdown(options, ['--', options.hip, 'reset'], 0)
        check_shutdown(options, ['--daemon', '--', options.hip], 0)
        for descriptor in ('retain', 'close'):
            command = ['--', options.hip, 'kfd', descriptor]
            check_shutdown(options, [*command, 'success'], 0)
            check_shutdown(options, [*command, 'fail'], 7)
    elif options.failed_daemon:
        check_shutdown(options, ['--daemon'], 1)
    else:
        check_shutdown(options, [], 0)


if __name__ == '__main__':
    main()
