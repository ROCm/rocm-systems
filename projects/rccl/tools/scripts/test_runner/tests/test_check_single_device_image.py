import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


RCCL_ROOT = Path(__file__).resolve().parents[4]
CHECKER = RCCL_ROOT / "cmake" / "scripts" / "check_single_device_image.py"

WRAPPER_SIZE = 24
SHT_PROGBITS = 1
SHT_STRTAB = 3


def make_elf64(sections):
    """A minimal little-endian ELF64 object with the given (name, size) sections."""
    names = [".shstrtab"] + [name for name, _ in sections]
    shstrtab = b"\0"
    name_offsets = []
    for name in names:
        name_offsets.append(len(shstrtab))
        shstrtab += name.encode() + b"\0"

    data = bytearray(64)
    shstrtab_off = len(data)
    data += shstrtab
    contents = []
    for _, size in sections:
        contents.append(len(data))
        data += bytes(size)
    while len(data) % 8:
        data += b"\0"
    shoff = len(data)

    shdrs = [bytes(64)]
    shdrs.append(struct.pack("<IIQQQQIIQQ", name_offsets[0], SHT_STRTAB, 0, 0,
                             shstrtab_off, len(shstrtab), 0, 0, 1, 0))
    for i, (_, size) in enumerate(sections):
        shdrs.append(struct.pack("<IIQQQQIIQQ", name_offsets[i + 1], SHT_PROGBITS,
                                 0, 0, contents[i], size, 0, 0, 8, 0))
    data += b"".join(shdrs)

    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    data[0:64] = ident + struct.pack("<HHIQQQIHHHHHH", 1, 62, 1, 0, 0, shoff, 0,
                                     64, 0, 0, 64, len(shdrs), 1)
    return bytes(data)


class CheckSingleDeviceImageTest(unittest.TestCase):
    def _run(self, content):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "librccl.so"
            path.write_bytes(content)
            return subprocess.run([sys.executable, str(CHECKER), str(path)],
                                  capture_output=True, text=True)

    def test_one_image_passes(self):
        result = self._run(make_elf64([(".hipFatBinSegment", WRAPPER_SIZE)]))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK (one device image)", result.stdout)

    def test_empty_segment_fails(self):
        result = self._run(make_elf64([(".hipFatBinSegment", 0)]))
        self.assertEqual(result.returncode, 1)
        self.assertIn("0 fat binary wrappers", result.stderr)

    def test_missing_segment_fails(self):
        result = self._run(make_elf64([(".text", 16)]))
        self.assertEqual(result.returncode, 1)
        self.assertIn("0 fat binary wrappers", result.stderr)

    def test_two_images_fail(self):
        result = self._run(make_elf64([(".hipFatBinSegment", 2 * WRAPPER_SIZE)]))
        self.assertEqual(result.returncode, 1)
        self.assertIn("2 fat binary wrappers", result.stderr)

    def test_segments_from_two_objects_are_summed(self):
        result = self._run(make_elf64([(".hipFatBinSegment", WRAPPER_SIZE),
                                       (".hipFatBinSegment", WRAPPER_SIZE)]))
        self.assertEqual(result.returncode, 1)
        self.assertIn("2 fat binary wrappers", result.stderr)

    def test_not_elf_fails(self):
        result = self._run(b"not an ELF file at all" + bytes(64))
        self.assertEqual(result.returncode, 1)
        self.assertIn("could not parse", result.stderr)

    def test_bad_usage(self):
        result = subprocess.run([sys.executable, str(CHECKER)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
