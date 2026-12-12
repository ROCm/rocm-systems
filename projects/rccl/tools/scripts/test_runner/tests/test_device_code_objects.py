import os
import struct
import tempfile
import unittest
from pathlib import Path
from subprocess import CalledProcessError
from unittest import mock

from lib.device_code_objects import (
    FATBIN_ALIGN,
    export_device_code_objects,
    read_elf_sections,
    split_bundles,
)

BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"
HOST_TARGET = "host-x86_64-unknown-linux-gnu-"
DEVICE_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx950"
DEVICE_TARGET_2 = "hipv4-amdgcn-amd-amdhsa--gfx942"


def make_elf(sections):
    """A minimal ELF64 little-endian file holding <sections> (name -> bytes)."""
    names = [""] + list(sections) + [".shstrtab"]
    strtab = b""
    name_offsets = []
    for name in names:
        name_offsets.append(len(strtab))
        strtab += name.encode() + b"\0"
    payloads = [b""] + list(sections.values()) + [strtab]

    body = b""
    offsets = []
    for payload in payloads:
        offsets.append(64 + len(body))
        body += payload
    shoff = 64 + len(body)

    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 0x28, shoff)
    struct.pack_into("<HHH", header, 0x3A, 64, len(names), len(names) - 1)

    table = b""
    for i, payload in enumerate(payloads):
        sh_type = 0 if i == 0 else 1
        table += struct.pack("<IIQQQQIIQQ", name_offsets[i], sh_type, 0, 0,
                             offsets[i], len(payload), 0, 0, 1, 0)
    return bytes(header) + body + table


def aligned_fatbin(*bundles):
    """Concatenate bundles the way the linker lays out per-TU .hip_fatbin input
    sections: each starts on a FATBIN_ALIGN boundary."""
    out = b""
    for bundle in bundles:
        out += bundle + b"\0" * (-len(bundle) % FATBIN_ALIGN)
    return out


def fake_bundler(listing, instrumented=True, fail=False):
    """subprocess.run stand-in for clang-offload-bundler. --list prints <listing>;
    --unbundle writes a code object with or without a coverage mapping."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(list(cmd))
        if fail:
            raise CalledProcessError(1, cmd, stderr="bad bundle")
        if "--list" in cmd:
            return mock.Mock(returncode=0, stdout="\n".join(listing) + "\n")
        output = next(a.split("=", 1)[1] for a in cmd if a.startswith("--output="))
        sections = {".text": b"code"}
        if instrumented:
            sections["__llvm_covmap"] = b"map"
        Path(output).write_bytes(make_elf(sections))
        return mock.Mock(returncode=0, stdout="")

    return run, calls


class ReadElfSectionsTest(unittest.TestCase):
    def test_reads_named_sections(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir, "a.out")
            path.write_bytes(make_elf({".hip_fatbin": b"fat", "__llvm_covmap": b"map"}))
            sections = read_elf_sections(path)
            self.assertEqual(sections[".hip_fatbin"], b"fat")
            self.assertEqual(sections["__llvm_covmap"], b"map")

    def test_non_elf_and_missing_files_have_no_sections(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir, "script.sh")
            path.write_bytes(b"#!/bin/sh\n")
            self.assertEqual(read_elf_sections(path), {})
            self.assertEqual(read_elf_sections(Path(temp_dir, "absent")), {})


class SplitBundlesTest(unittest.TestCase):
    def test_splits_at_each_aligned_bundle(self):
        first = BUNDLE + b"first"
        second = b"CCOB" + b"compressed"
        bundles = split_bundles(aligned_fatbin(first, second))
        self.assertEqual(len(bundles), 2)
        self.assertTrue(bundles[0].startswith(first))
        self.assertTrue(bundles[1].startswith(second))

    def test_magic_inside_a_code_object_does_not_split(self):
        bundle = BUNDLE + b"x" * 100 + BUNDLE + b"CCOB"
        self.assertEqual(len(split_bundles(aligned_fatbin(bundle))), 1)


class ExportDeviceCodeObjectsTest(unittest.TestCase):
    def _binary(self, root, fatbin):
        path = Path(root, "rccl-UnitTestsFixtures")
        sections = {".text": b"host"}
        if fatbin is not None:
            sections[".hip_fatbin"] = fatbin
        path.write_bytes(make_elf(sections))
        return path

    def test_exports_every_device_target_of_every_bundle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            binary = self._binary(temp_dir, aligned_fatbin(BUNDLE + b"a", BUNDLE + b"b"))
            out_dir = Path(temp_dir, "out")
            run, calls = fake_bundler([HOST_TARGET, DEVICE_TARGET, DEVICE_TARGET_2])

            exported = export_device_code_objects(str(binary), str(out_dir), "bundler", run=run)

            self.assertEqual([Path(p).name for p in exported],
                             ["rccl-UnitTestsFixtures.0.gfx950.elf",
                              "rccl-UnitTestsFixtures.0.gfx942.elf",
                              "rccl-UnitTestsFixtures.1.gfx950.elf",
                              "rccl-UnitTestsFixtures.1.gfx942.elf"])
            targets = [next(a for a in c if a.startswith("--targets=")) for c in calls if "--unbundle" in c]
            self.assertEqual(targets, [f"--targets={t}" for t in (DEVICE_TARGET, DEVICE_TARGET_2) * 2])
            # The per-bundle scratch files do not outlive the export.
            self.assertEqual(sorted(os.listdir(out_dir)),
                             sorted(Path(p).name for p in exported))

    def test_uninstrumented_code_objects_are_dropped(self):
        # -fgpu-rdc test TUs are not instrumented, and llvm-cov fails on an
        # --object with no coverage mapping.
        with tempfile.TemporaryDirectory() as temp_dir:
            binary = self._binary(temp_dir, aligned_fatbin(BUNDLE + b"a"))
            out_dir = Path(temp_dir, "out")
            run, _ = fake_bundler([DEVICE_TARGET], instrumented=False)

            self.assertEqual(export_device_code_objects(str(binary), str(out_dir), "bundler", run=run), [])
            self.assertEqual(os.listdir(out_dir), [])

    def test_binary_without_device_code_exports_nothing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            binary = self._binary(temp_dir, None)
            run, calls = fake_bundler([DEVICE_TARGET])
            self.assertEqual(export_device_code_objects(str(binary), str(Path(temp_dir, "out")),
                                                        "bundler", run=run), [])
            self.assertEqual(calls, [])

    def test_bundler_failure_propagates_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            binary = self._binary(temp_dir, aligned_fatbin(BUNDLE + b"a"))
            out_dir = Path(temp_dir, "out")
            run, _ = fake_bundler([DEVICE_TARGET], fail=True)
            with self.assertRaises(CalledProcessError):
                export_device_code_objects(str(binary), str(out_dir), "bundler", run=run)
            self.assertEqual(os.listdir(out_dir), [])


if __name__ == "__main__":
    unittest.main()
