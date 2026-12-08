import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class GinAllGatherPrerequisiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise unittest.SkipTest("a C++ compiler is required")
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        source = Path(cls.directory.name) / "probe.cpp"
        cls.binary = Path(cls.directory.name) / "probe"
        source.write_text(
            '#include "SymmetricMemPrereq.hpp"\n'
            '#include <iostream>\n'
            'int main(int count, char** arguments) {\n'
            '  if (count != 6) return 2;\n'
            '  const char* arch = std::string(arguments[1]) == "null" ? nullptr : arguments[1];\n'
            '  std::cout << RCCLTestGuards::ginAllGatherWindowSkipReason(\n'
            '      arch, std::stoll(arguments[2]), std::stoll(arguments[3]),\n'
            '      std::stoull(arguments[4]), std::string(arguments[5]) == "1");\n'
            '}\n'
        )
        subprocess.run(
            [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(Path(__file__).parent / "common"), str(source), "-o", str(cls.binary)],
            check=True, capture_output=True, text=True,
        )

    def reason(self, arch, minimum, maximum, required=16 * 1024 * 1024, trays=False):
        return subprocess.check_output(
            [str(self.binary), arch, str(minimum), str(maximum), str(required), str(int(trays))],
            text=True,
        )

    def test_other_architectures_keep_existing_assertions(self):
        for arch in ("gfx942", "gfx950", "null"):
            with self.subTest(arch=arch):
                self.assertEqual(self.reason(arch, -1, -1), "")

    def test_default_or_partial_overrides_skip_gfx1250(self):
        for minimum, maximum in ((-1, -1), (0, -1), (-1, 2**63 - 1), (1, 2**63 - 1)):
            with self.subTest(minimum=minimum, maximum=maximum):
                self.assertIn("launch environment", self.reason("gfx1250", minimum, maximum))

    def test_maximum_uses_total_receive_bytes(self):
        required = 16 * 1024 * 1024
        self.assertNotEqual(self.reason("gfx1250", 0, required - 1), "")
        self.assertEqual(self.reason("gfx1250", 0, required), "")
        self.assertEqual(self.reason("gfx1250:sramecc+", 0, 2**63 - 1), "")

    def test_architecture_suffix_keeps_restrictions(self):
        for arch in ("gfx1250:sramecc+", "gfx1250:sramecc+:xnack-"):
            with self.subTest(arch=arch):
                self.assertIn("launch environment", self.reason(arch, -1, -1))
                self.assertIn("across gfx1250 trays", self.reason(arch, 0, 2**63 - 1, trays=True))

    def test_cross_tray_cannot_be_enabled_by_size_overrides(self):
        self.assertIn("across gfx1250 trays", self.reason("gfx1250", 0, 2**63 - 1, trays=True))


if __name__ == "__main__":
    unittest.main()
