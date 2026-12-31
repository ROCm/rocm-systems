"""Tests for check_m2n_wheels: what the M2N wheel pair must not ship.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import io
import os
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))
import check_m2n_wheels as cw

ARCHS = ["gfx90a", "gfx942", "gfx950"]
NEEDS_RCCL = "0x0001 (NEEDED)  Shared library: [librccl.so.1]"


SDK = "10.3.0a20261203"


def device_extras(*archs: str, sdk: str = SDK) -> str:
    """The Provides-Extra and Requires-Dist lines a device-<arch> extra turns into."""
    return "".join(
        f"Provides-Extra: device-{arch}\n"
        f'Requires-Dist: rocm[device-{arch}]=={sdk}; extra == "device-{arch}"\n'
        for arch in archs)


def metadata(name: str, *, requires: str = "", archs: tuple[str, ...] = tuple(ARCHS),
             sdk: str = SDK) -> bytes:
    return (f"Name: {name}\nRequires-Dist: rocm[libraries]=={sdk}\n"
            f"{requires}{device_extras(*archs, sdk=sdk)}").encode()


def payload(archs: str = "gfx90a gfx942 gfx950", **extra: bytes) -> dict[str, bytes]:
    members = {
        cw.M2N_LIBRARY: b"\x7fELF-not-really",
        cw.M2N_ARCHS: archs.encode(),
        cw.M2N_HEADER: b"// nccl_m2n.h",
        "nccl_extensions-0.1.0.dist-info/METADATA":
            metadata("nccl-extensions", requires="Requires-Dist: nccl4py==0.2.0+rocm\n"),
    }
    members.update(extra)
    return members


class Wheelhouse:
    """A directory of wheels built from in-memory member maps."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)

    def add(self, name: str, members: dict[str, bytes] | None = None) -> Path:
        if members is None and name.startswith("nccl4py-"):
            # nccl4py carries the device extras too, so give it the METADATA a real one has.
            members = {"nccl4py-0.2.0.dist-info/METADATA": metadata("nccl4py")}
        wheel = self.path / name
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for member, data in (members or {}).items():
                archive.writestr(member, data)
        wheel.write_bytes(buf.getvalue())
        return wheel

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.tmp.cleanup()


def readelf(stdout: str = NEEDS_RCCL):
    """Stand in for readelf, which cannot read the stub libraries built here."""
    return mock.patch.object(
        cw.subprocess, "run",
        return_value=mock.Mock(stdout=stdout, stderr="", returncode=0))


def run(wheelhouse: Wheelhouse, archs: str = "gfx90a;gfx942;gfx950",
        dynamic: str = NEEDS_RCCL) -> tuple[int, str]:
    argv = ["check_m2n_wheels.py", "--wheelhouse", os.fspath(wheelhouse.path),
            "--gpu-archs", archs]
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, "argv", argv), readelf(dynamic), \
            mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
        code = cw.main()
    return code, out.getvalue() + err.getvalue()


def good(wheelhouse: Wheelhouse, **extra: bytes) -> None:
    wheelhouse.add(
        "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        payload(**extra))
    wheelhouse.add("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_x86_64.whl")


class CheckWheels(unittest.TestCase):
    def test_a_complete_pair_passes(self):
        with Wheelhouse() as house:
            good(house)
            code, output = run(house)
        self.assertEqual(code, 0, output)
        self.assertIn("2 wheel(s) OK", output)

    def test_an_empty_wheelhouse_reports_both_distributions(self):
        with Wheelhouse() as house:
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("no nccl_extensions wheel", output)
        self.assertIn("no nccl4py wheel", output)

    def test_missing_nccl4py_is_not_a_shippable_pair(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl",
                payload())
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("no nccl4py wheel", output)

    def test_wrong_gpu_archs_are_reported(self):
        with Wheelhouse() as house:
            good(house)
            code, output = run(house, archs="gfx942")
        self.assertEqual(code, 1)
        self.assertIn("built for gfx90a gfx942 gfx950, expected gfx942", output)

    def test_target_features_are_dropped_before_comparing(self):
        with Wheelhouse() as house:
            good(house)
            code, output = run(house, archs="gfx950:xnack-;gfx90a;gfx942")
        self.assertEqual(code, 0, output)

    def test_archs_separated_by_spaces_are_accepted(self):
        """Makefile.rocm's OFFLOAD_ARCH takes either separator, so this must too."""
        with Wheelhouse() as house:
            good(house)
            code, output = run(house, archs="gfx90a gfx942 gfx950")
        self.assertEqual(code, 0, output)

    def test_a_missing_payload_member_is_reported(self):
        for required in (cw.M2N_LIBRARY, cw.M2N_ARCHS, cw.M2N_HEADER):
            with self.subTest(required=required), Wheelhouse() as house:
                members = payload()
                del members[required]
                house.add(
                    "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl", members)
                house.add("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_x86_64.whl")
                code, output = run(house)
                self.assertEqual(code, 1)
                self.assertIn(f"{required} is missing", output)

    def test_a_library_without_rccl_fails_the_whole_check(self):
        """check_payload must reach check_library, not just report the payload."""
        with Wheelhouse() as house:
            good(house)
            code, output = run(
                house, dynamic="0x0001 (NEEDED)  Shared library: [libc.so.6]")
        self.assertEqual(code, 1)
        self.assertIn(f"does not need {cw.RCCL_SONAME}", output)

    def test_a_vendored_rocm_runtime_is_reported(self):
        with Wheelhouse() as house:
            good(house, **{"nccl_extensions.libs/librccl-abc123.so.1": b"vendored"})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("vendors nccl_extensions.libs/librccl-abc123.so.1", output)

    def test_every_auditwheel_exclusion_is_covered(self):
        """NEVER_VENDORED must list each --exclude in nccl_m2n's repair command."""
        pyproject = (Path(__file__).resolve().parents[5]
                     / "projects/rccl/bindings/nccl_m2n/pyproject.toml").read_text()
        repair = pyproject.split("repair-wheel-command")[1].split('"""')[1]
        excluded = re.findall(r"--exclude\s+(\S+?)\.so[\.\d]*", repair)
        self.assertTrue(excluded)
        for library in excluded:
            self.assertIn(library, cw.NEVER_VENDORED)

    def test_a_vendored_rocprofiler_register_is_reported(self):
        with Wheelhouse() as house:
            good(house, **{
                "nccl_extensions.libs/librocprofiler-register-abc123.so.0": b"vendored"})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("vendors nccl_extensions.libs/librocprofiler-register-abc123.so.0",
                      output)

    def test_a_non_manylinux_tag_is_reported(self):
        with Wheelhouse() as house:
            house.add("nccl_extensions-0.1.0-cp312-cp312-linux_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp312-cp312-linux_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("not tagged manylinux_2_28", output)

    def test_another_architecture_is_reported(self):
        """manylinux_2_28_aarch64 contains manylinux_2_28, so match the whole tag."""
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_aarch64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_aarch64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn(f"not tagged {cw.PLATFORM}", output)

    def test_a_compressed_platform_tag_set_is_accepted(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp312-cp312-"
                "manylinux_2_28_x86_64.manylinux2014_x86_64.whl", payload())
            house.add(
                "nccl4py-0.2.0+rocm-cp312-cp312-"
                "manylinux_2_28_x86_64.manylinux2014_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 0, output)

    def test_an_nccl4py_for_another_architecture_does_not_pair(self):
        """Matching version, Python and ABI is not a pair pip can install."""
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_aarch64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn(
            f"no nccl4py==0.2.0+rocm for cp312-cp312-{cw.PLATFORM}", output)

    def test_an_nccl4py_that_does_not_satisfy_the_pin_is_reported(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0-cp312-cp312-manylinux_2_28_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("needs nccl4py==0.2.0+rocm but this run built 0.2.0", output)

    def test_an_interpreter_without_its_nccl4py_is_reported(self):
        """A version match is not enough: the pair is built per interpreter."""
        with Wheelhouse() as house:
            good(house)
            house.add(
                "nccl_extensions-0.1.0-cp313-cp313-manylinux_2_28_x86_64.whl", payload())
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("no nccl4py==0.2.0+rocm for cp313-cp313", output)

    def test_a_free_threaded_extension_needs_a_free_threaded_nccl4py(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp314-cp314t-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp314-cp314-manylinux_2_28_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("no nccl4py==0.2.0+rocm for cp314-cp314t", output)

    def test_a_free_threaded_pair_passes(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp314-cp314t-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp314-cp314t-manylinux_2_28_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 0, output)

    def test_an_abi3_nccl4py_pairs_with_a_newer_interpreter(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp313-cp313-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp310-abi3-manylinux_2_28_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 0, output)

    def test_an_abi3_nccl4py_above_the_interpreter_is_reported(self):
        """pip will not put a cp314-abi3 wheel on 3.10, so neither will this pass."""
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp310-cp310-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp314-abi3-manylinux_2_28_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("no nccl4py==0.2.0+rocm for cp310-cp310", output)

    def test_a_cpython_specific_none_nccl4py_below_the_interpreter_is_reported(self):
        """pip takes cp310-abi3 on 3.13 but not cp310-none, so neither does this."""
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp313-cp313-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp310-none-manylinux_2_28_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("no nccl4py==0.2.0+rocm for cp313-cp313", output)

    def test_an_abi3_nccl4py_does_not_pair_with_a_free_threaded_extension(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp314-cp314t-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp310-abi3-manylinux_2_28_x86_64.whl")
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("no nccl4py==0.2.0+rocm for cp314-cp314t", output)


    def test_an_unpinned_nccl4py_is_reported(self):
        with Wheelhouse() as house:
            good(house, **{"nccl_extensions-0.1.0.dist-info/METADATA":
                           b"Name: nccl-extensions\nRequires-Dist: nccl4py>=0.2.0\n"})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("does not pin an exact nccl4py version", output)

    def test_an_architecture_with_no_device_extra_is_reported(self):
        with Wheelhouse() as house:
            good(house, **{"nccl_extensions-0.1.0.dist-info/METADATA": metadata(
                "nccl-extensions", requires="Requires-Dist: nccl4py==0.2.0+rocm\n",
                archs=("gfx90a", "gfx942"))})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("built for gfx950 but has no device-gfx950 extra", output)

    def test_a_device_extra_naming_another_sdk_build_is_reported(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_x86_64.whl",
                      {"nccl4py-0.2.0.dist-info/METADATA": metadata(
                          "nccl4py", sdk="10.3.0a20261203").replace(
                              b"rocm[device-gfx942]==10.3.0a20261203",
                              b"rocm[device-gfx942]==10.4.0a20261222")})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("device-gfx942 extra wants ROCm 10.4.0a20261222", output)

    def test_a_device_extra_that_forwards_nothing_is_reported(self):
        with Wheelhouse() as house:
            good(house, **{"nccl_extensions-0.1.0.dist-info/METADATA": (
                b"Name: nccl-extensions\nRequires-Dist: nccl4py==0.2.0+rocm\n"
                b"Requires-Dist: rocm[libraries]==10.3.0a20261203\n"
                + device_extras("gfx90a", "gfx950").encode()
                + b"Provides-Extra: device-gfx942\n")})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn(
            "device-gfx942 extra does not require rocm[device-gfx942]", output)

    def test_a_wheel_without_metadata_is_reported_for_either_distribution(self):
        """pip cannot install such an archive, and the checks that read METADATA only skip it."""
        with Wheelhouse() as house:
            house.add("nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl", payload())
            # No members at all, so no METADATA either.
            house.add("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_x86_64.whl", {})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_x86_64.whl: no METADATA",
                      output)
        self.assertEqual(output.count("no METADATA"), 1, output)

    def test_a_packaged_sitecustomize_is_reported(self):
        """It runs on every import, so a copy inside a wheel reaches every user."""
        for member in ("nccl/_extensions/sitecustomize.py", "rocm/sitecustomize.py"):
            with self.subTest(member=member), Wheelhouse() as house:
                good(house, **{member: b"# hook"})
                code, output = run(house)
            self.assertEqual(code, 1)
            self.assertIn("sitecustomize.py", output)

    def test_a_sitecustomize_in_the_nccl4py_wheel_is_reported(self):
        with Wheelhouse() as house:
            house.add(
                "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl", payload())
            house.add("nccl4py-0.2.0+rocm-cp312-cp312-manylinux_2_28_x86_64.whl",
                      {"nccl4py-0.2.0.dist-info/METADATA": metadata("nccl4py"),
                       "nccl/sitecustomize.py": b"# hook"})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("sitecustomize.py", output)

    def test_a_pin_without_a_local_version_is_reported(self):
        with Wheelhouse() as house:
            good(house, **{"nccl_extensions-0.1.0.dist-info/METADATA":
                           b"Name: nccl-extensions\nRequires-Dist: nccl4py==0.2.0\n"})
            code, output = run(house)
        self.assertEqual(code, 1)
        self.assertIn("NVIDIA's nccl4py on PyPI satisfies it too", output)


class Satisfies(unittest.TestCase):
    """An interpreter-agnostic nccl4py still has to be one pip would install."""

    PIN = "0.2.0+rocm"
    CASES = (
        # nccl4py wheel tags, extension's tags, installable
        ("cp312-cp312", "cp312-cp312", True),
        ("cp312-cp312", "cp313-cp313", False),
        ("cp310-abi3", "cp313-cp313", True),
        ("cp310-abi3", "cp310-cp310", True),
        ("cp314-abi3", "cp310-cp310", False),
        ("cp310-abi3", "cp314-cp314t", False),
        ("py3-none", "cp310-cp310", True),
        ("py3-none", "cp314-cp314t", True),
        ("py310-none", "cp313-cp313", True),
        ("py312-none", "cp310-cp310", False),
        ("cp312-cp312", "cp312-cp312t", False),
        # A CPython tag with no ABI is that interpreter only, unlike cp310-abi3 and
        # py310-none, which both reach 3.13, and the stable ABI is a CPython one, so
        # py3-abi3 reaches nothing. Every row checked against packaging.tags.sys_tags().
        ("cp313-none", "cp313-cp313", True),
        ("cp314-none", "cp314-cp314t", True),
        ("cp310-none", "cp313-cp313", False),
        ("cp313-none", "cp310-cp310", False),
        ("py3-abi3", "cp312-cp312", False),
        ("py310-abi3", "cp313-cp313", False),
    )

    def test_pairs_pip_could_resolve_are_the_ones_accepted(self):
        for tags, wanted, expected in self.CASES:
            with self.subTest(nccl4py=tags, extension=wanted):
                wheel = Path(f"nccl4py-{self.PIN}-{tags}-manylinux_2_28_x86_64.whl")
                self.assertEqual(
                    cw.satisfies(wheel, self.PIN, tuple(wanted.split("-"))), expected)

    def test_a_version_mismatch_is_never_satisfied(self):
        wheel = Path("nccl4py-0.2.0-py3-none-any.whl")
        self.assertFalse(cw.satisfies(wheel, self.PIN, ("cp312", "cp312")))


class PlatformCompatible(unittest.TestCase):
    """The platform half of a pair, which satisfies() does not look at."""

    CASES = (
        # nccl4py ABI and platform tag, extension platform tag, installable together
        ("cp312", "manylinux_2_28_x86_64", "manylinux_2_28_x86_64", True),
        ("cp312", "manylinux_2_28_aarch64", "manylinux_2_28_x86_64", False),
        ("cp312", "manylinux_2_28_x86_64.manylinux2014_x86_64",
         "manylinux_2_28_x86_64", True),
        ("none", "any", "manylinux_2_28_x86_64", True),
        # A compiled ABI always has a platform, so pip pairs 'any' with none other.
        ("cp312", "any", "manylinux_2_28_x86_64", False),
        ("abi3", "any", "manylinux_2_28_x86_64", False),
    )

    def test_only_pairs_sharing_a_platform_are_accepted(self):
        for abi, theirs, ours, expected in self.CASES:
            with self.subTest(nccl4py=f"{abi}-{theirs}", extension=ours):
                self.assertEqual(
                    cw.platform_compatible(
                        Path(f"nccl4py-0.2.0+rocm-cp312-{abi}-{theirs}.whl"),
                        Path(f"nccl_extensions-0.1.0-cp312-cp312-{ours}.whl")),
                    expected)


class WheelTags(unittest.TestCase):
    def test_tags_come_from_the_fields_before_the_platform(self):
        self.assertEqual(
            cw.wheel_tags(Path("nccl4py-0.2.0+rocm-cp314-cp314t-manylinux_2_28_x86_64.whl")),
            ("cp314", "cp314t"))

    def test_an_optional_build_tag_does_not_shift_them(self):
        self.assertEqual(
            cw.wheel_tags(Path("nccl4py-0.2.0-1-cp312-cp312-manylinux_2_28_x86_64.whl")),
            ("cp312", "cp312"))

    def test_a_name_that_is_not_a_wheel_has_no_tags(self):
        self.assertEqual(cw.wheel_tags(Path("nccl4py-0.2.0.whl")), ("", ""))


class CheckLibrary(unittest.TestCase):
    def test_a_library_that_does_not_need_rccl_is_reported(self):
        errors: list[str] = []
        with readelf("0x0001 (NEEDED)  Shared library: [libc.so.6]"):
            cw.check_library(Path("wheel.whl"), b"\x7fELF", errors)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn(f"does not need {cw.RCCL_SONAME}", errors[0])

    def test_a_library_readelf_cannot_read_is_reported(self):
        errors: list[str] = []
        failure = cw.subprocess.CalledProcessError(1, "readelf", stderr="not an ELF file")
        with mock.patch.object(cw.subprocess, "run", side_effect=failure):
            cw.check_library(Path("wheel.whl"), b"junk", errors)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("not an ELF file", errors[0])

    def test_a_missing_readelf_is_reported_rather_than_ignored(self):
        errors: list[str] = []
        with mock.patch.object(cw.subprocess, "run", side_effect=FileNotFoundError):
            cw.check_library(Path("wheel.whl"), b"\x7fELF", errors)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("readelf not found", errors[0])


if __name__ == "__main__":
    unittest.main()
