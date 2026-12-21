# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run the API suite with the checkout available to isolated worker interpreters."""

from pathlib import Path
import site
import subprocess
import tempfile
import venv


def main():
    tests = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
        # Workers clear PYTHONPATH. Give them the checkout as an installed
        # package without modifying the configured interpreter or fetching wheels.
        venv.EnvBuilder(symlinks=True, system_site_packages=True).create(directory)
        python = Path(directory, "bin/python")
        packages = Path(
            subprocess.check_output(
                [python, "-c", "import site; print(site.getsitepackages()[0])"],
                text=True,
            ).strip()
        )
        (packages / "rocjitsu").symlink_to(tests.parent / "rocjitsu")
        # A nested venv otherwise loses cloudpickle and optional torch from
        # the configured interpreter's own site-packages.
        (packages / "configured-python.pth").write_text(
            "\n".join(site.getsitepackages()) + "\n"
        )
        return subprocess.call([python, "-B", tests / "test_api.py", "-v"])


if __name__ == "__main__":
    raise SystemExit(main())
