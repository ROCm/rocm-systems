import os
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


RCCL_ROOT = Path(__file__).resolve().parents[4]
DEVICE_COVERAGE_MODULE = RCCL_ROOT / "cmake" / "DeviceCoverage.cmake"

# The amdgcn profile-runtime candidates probed by DeviceCoverage.cmake, in the
# same priority order as RCCL_DEVICE_PROFILE_RUNTIME_RELPATHS.
PRIMARY_RUNTIME_RELPATH = "lib/amdgcn-amd-amdhsa/libclang_rt.profile.a"
AMDGPU_RUNTIME_RELPATH = "lib/amdgpu-amd-amdhsa/libclang_rt.profile.a"
FALLBACK_RUNTIME_RELPATH = "lib/linux/libclang_rt.profile-amdgcn.a"


@unittest.skipUnless(shutil.which("cmake"), "cmake not available on PATH")
class DeviceCoverageCMakeTest(unittest.TestCase):
    def _run_cmake_probe(self, compiler_body, probe_call, extra_defs=None,
                         check=True):
        """Shared cmake -P scaffold: fake compiler, probe script, result file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            compiler = root / "amdclang++"
            compiler.write_text("#!/bin/sh\n" + compiler_body)
            compiler.chmod(0o755)

            result_file = root / "result.txt"
            argv_file = root / "argv.txt"
            script = root / "probe.cmake"
            script.write_text(
                f'include("{DEVICE_COVERAGE_MODULE}")\n' + probe_call
            )
            env = os.environ.copy()
            env["ARGV_FILE"] = str(argv_file)
            cmd = [
                "cmake",
                f"-DCOMPILER={compiler}",
                f"-DRESULT_FILE={result_file}",
                "-P",
                str(script),
            ]
            for key, value in (extra_defs or {}).items():
                cmd.insert(-2, f"-D{key}={value}")
            completed = subprocess.run(
                cmd,
                check=check,
                env=env,
                capture_output=True,
                text=True,
            )
            result = result_file.read_text() if result_file.exists() else ""
            argv = argv_file.read_text() if argv_file.exists() else ""
            return root, result, argv, completed

    def test_coverage_objects_are_relative_and_exclude_only_standalone_bundle(self):
        probe_call = (
            'get_filename_component(root "${RESULT_FILE}" DIRECTORY)\n'
            'set(build_dir "${root}/build tree")\n'
            'rccl_get_device_coverage_objects("${build_dir}"\n'
            '  "${build_dir}/device_build/common.o" objects\n'
            '  "${build_dir}/device_build/common.o"\n'
            '  "${build_dir}/device_build/collectives.o"\n'
            '  "${build_dir}/device_build/nested/common.o"\n'
            '  "${build_dir}/device_build/diagnostic helper.o")\n'
            'string(REPLACE ";" "\\n" contents "${objects}")\n'
            'file(WRITE "${RESULT_FILE}" "${contents}\\n")\n'
        )
        _root, result, _argv, _completed = self._run_cmake_probe(
            "true\n", probe_call
        )

        self.assertEqual(
            result,
            "device_build/collectives.o\n"
            "device_build/nested/common.o\n"
            "device_build/diagnostic helper.o\n",
        )

    def test_coverage_objects_replace_previous_list(self):
        probe_call = (
            'get_filename_component(root "${RESULT_FILE}" DIRECTORY)\n'
            'set(common "${root}/device_build/common.o")\n'
            'rccl_get_device_coverage_objects("${root}" "${common}" objects\n'
            '  "${common}" "${root}/device_build/old.o")\n'
            'rccl_get_device_coverage_objects("${root}" "${common}" objects\n'
            '  "${common}" "${root}/device_build/new.o")\n'
            'file(WRITE "${RESULT_FILE}" "${objects}")\n'
        )
        _root, result, _argv, _completed = self._run_cmake_probe(
            "true\n", probe_call
        )

        self.assertEqual(result, "device_build/new.o")

    def test_coverage_objects_empty_without_library_objects(self):
        probe_call = (
            'get_filename_component(root "${RESULT_FILE}" DIRECTORY)\n'
            'set(common "${root}/device_build/common.o")\n'
            'set(objects stale)\n'
            'rccl_get_device_coverage_objects("${root}" "${common}" objects\n'
            '  "${common}")\n'
            'file(WRITE "${RESULT_FILE}" "${objects}")\n'
        )
        _root, result, _argv, _completed = self._run_cmake_probe(
            "true\n", probe_call
        )

        self.assertEqual(result, "")

    def _check_manifest_reconfiguration(self, request, capability_error):
        linker = (RCCL_ROOT / "cmake" / "DeviceLinker.cmake").read_text()
        start = linker.rindex("\nif(ENABLE_FULL_COVERAGE)")
        end = linker.index("\nadd_custom_target(device_linker_build", start)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            build = root / "build tree"
            source.mkdir()
            (source / "CMakeLists.txt").write_text(
                'cmake_minimum_required(VERSION 3.16)\n'
                'project(ManifestReconfigure NONE)\n'
                f'include("{DEVICE_COVERAGE_MODULE}")\n'
                'rccl_resolve_full_coverage("${REQUEST}" ON TRUE 71500 "7.15.0"\n'
                '  "${CAPABILITY_ERROR}" ENABLE_FULL_COVERAGE blocker)\n'
                'set(DEVICE_BUILD_DIR "${PROJECT_BINARY_DIR}/device_build")\n'
                'set(COMMON_FAT_OBJ "${DEVICE_BUILD_DIR}/common.o")\n'
                'set(DEVICE_LINKER_OBJECTS "${COMMON_FAT_OBJ}"\n'
                '  "${DEVICE_BUILD_DIR}/${OBJECT_NAME}")\n'
                + linker[start:end]
            )

            def configure(coverage, error="", object_name="old.o"):
                completed = subprocess.run(
                    ["cmake", "-S", str(source), "-B", str(build),
                     f"-DREQUEST={coverage}", f"-DCAPABILITY_ERROR={error}",
                     f"-DOBJECT_NAME={object_name}"],
                    capture_output=True, text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

            manifest = build / "device_build/coverage_objects.txt"
            configure(request, capability_error)
            self.assertFalse(manifest.exists())
            configure("ON")
            self.assertEqual(manifest.read_text(), "device_build/old.o\n")
            retained_object = manifest.parent / "old.o"
            retained_object.write_bytes(b"retain linked objects")
            configure(request, capability_error)
            self.assertFalse(manifest.exists())
            self.assertEqual(retained_object.read_bytes(), b"retain linked objects")
            configure("ON", object_name="new.o")
            self.assertEqual(manifest.read_text(), "device_build/new.o\n")

    def test_manifest_removed_when_coverage_disabled(self):
        self._check_manifest_reconfiguration("OFF", "")

    def test_manifest_removed_when_auto_loses_coverage_support(self):
        self._check_manifest_reconfiguration("AUTO", "device profile runtime unavailable")

    def run_host_probe(self, create_runtime,
                       runtime_name="libclang_rt.profile_rocm.a",
                       fake_compiler_reply=None):
        """Run the host probe against a fake compiler.

        By default the fake echoes the runtime path for every query;
        fake_compiler_reply(runtime) supplies a different shell body.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runtime = root / runtime_name
            printed = str(runtime) if create_runtime else runtime.name
            if create_runtime:
                runtime.touch()

            reply = (
                fake_compiler_reply(runtime) if fake_compiler_reply
                else f"printf '%s\\n' '{printed}'\n"
            )
            compiler_body = (
                'printf "%s\\n" "$@" >> "${ARGV_FILE:-/dev/null}"\n' + reply
            )
            probe_call = (
                "rccl_find_host_rocm_profile_runtime("
                '"${COMPILER}" runtime)\n'
                'file(WRITE "${RESULT_FILE}" "${runtime}")\n'
            )
            _root, result, argv, _completed = self._run_cmake_probe(
                compiler_body, probe_call
            )
            return runtime, result, argv

    def run_device_probe(self, runtime_relpaths):
        """Run the device probe against a fake compiler whose resource dir
        holds an archive at each of runtime_relpaths.

        Returns the resource dir, the "<runtime>\\n<reason>" result and argv.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            resource_dir = Path(temp_dir) / "resource"
            resource_dir.mkdir()
            for relpath in runtime_relpaths:
                runtime = resource_dir / relpath
                runtime.parent.mkdir(parents=True, exist_ok=True)
                runtime.touch()
            compiler_body = (
                'printf "%s\\n" "$@" >> "${ARGV_FILE:-/dev/null}"\n'
                f"printf '%s\\n' '{resource_dir}'\n"
            )
            probe_call = (
                "rccl_find_device_profile_runtime("
                '"${COMPILER}" runtime reason)\n'
                'file(WRITE "${RESULT_FILE}" "${runtime}\\n${reason}")\n'
            )
            _root, result, argv, _ = self._run_cmake_probe(
                compiler_body, probe_call
            )
            return resource_dir, result, argv

    def test_probe_finds_selected_compiler_profile_runtime(self):
        resource_dir, result, argv = self.run_device_probe(
            [PRIMARY_RUNTIME_RELPATH]
        )

        self.assertEqual(result, f"{resource_dir / PRIMARY_RUNTIME_RELPATH}\n")
        self.assertIn("--target=amdgcn-amd-amdhsa", argv)
        self.assertIn("-fprofile-instr-generate", argv)
        self.assertIn("-fcoverage-mapping", argv)
        self.assertIn("-print-resource-dir", argv)

    def test_probe_finds_amdgpu_triple_profile_runtime(self):
        # Newer ROCm compilers install the device runtime only under lib/amdgpu-amd-amdhsa/.
        resource_dir, result, _argv = self.run_device_probe(
            [AMDGPU_RUNTIME_RELPATH]
        )

        self.assertEqual(result, f"{resource_dir / AMDGPU_RUNTIME_RELPATH}\n")

    def test_probe_prefers_amdgcn_triple_when_both_exist(self):
        # A toolchain that already resolved the amdgcn archive must keep it.
        resource_dir, result, _argv = self.run_device_probe(
            [AMDGPU_RUNTIME_RELPATH, PRIMARY_RUNTIME_RELPATH]
        )

        self.assertEqual(result, f"{resource_dir / PRIMARY_RUNTIME_RELPATH}\n")

    def test_probe_finds_linux_fallback_profile_runtime(self):
        # Only the last candidate (lib/linux/...-amdgcn.a) exists, exercising
        # the final loop iteration in rccl_find_device_profile_runtime.
        resource_dir, result, argv = self.run_device_probe(
            [FALLBACK_RUNTIME_RELPATH]
        )

        self.assertEqual(result, f"{resource_dir / FALLBACK_RUNTIME_RELPATH}\n")
        self.assertIn("-print-resource-dir", argv)

    def test_probe_explains_missing_profile_runtime(self):
        _resource_dir, result, _argv = self.run_device_probe([])

        self.assertTrue(result.startswith("\nthe selected compiler"))
        self.assertIn("libclang_rt.profile.a", result)

    def test_probe_rejects_compiler_without_device_coverage_flags(self):
        compiler_body = (
            'printf "%s\\n" "$@" >> "${ARGV_FILE:-/dev/null}"\n'
            "case \"$*\" in *-fcoverage-mapping*) "
            "echo unsupported >&2; exit 2;; esac\n"
            "printf '%s\\n' /tmp/resource\n"
        )
        probe_call = (
            "rccl_find_device_profile_runtime("
            '"${COMPILER}" runtime reason)\n'
            'file(WRITE "${RESULT_FILE}" "${runtime}\\n${reason}")\n'
        )
        _root, result, argv, _ = self._run_cmake_probe(compiler_body, probe_call)

        self.assertTrue(result.startswith("\nthe selected compiler"))
        self.assertIn("rejected device coverage flags", result)
        self.assertIn("-fcoverage-mapping", argv)

    def _run_rdc_host_coverage_probe(self, compiler_body):
        probe_call = (
            "rccl_compiler_supports_rdc_host_coverage("
            '"${COMPILER}" "${CMAKE_CURRENT_LIST_DIR}/rdc-probe" ok reason)\n'
            'file(WRITE "${RESULT_FILE}" "${ok}\\n${reason}")\n'
        )
        return self._run_cmake_probe(
            'printf "%s\\n" "$@" >> "${ARGV_FILE:-/dev/null}"\n' + compiler_body,
            probe_call,
        )

    def test_rdc_host_coverage_probe_accepts_fixed_compiler(self):
        cat_source = (
            'for a in "$@"; do case "$a" in *.hip) '
            'cat "$a" >> "${ARGV_FILE:-/dev/null}";; esac; done\n'
        )
        _root, result, argv, _ = self._run_rdc_host_coverage_probe(cat_source)

        self.assertEqual(result, "TRUE\n")
        flat_argv = argv.replace("\n", " ")
        for flag in ("-fgpu-rdc", "--offload-host-only", "-fprofile-instr-generate"):
            self.assertIn(flag, flat_argv)
        self.assertIn("= rccl_probe_init();", argv)

    def test_rdc_host_coverage_probe_reports_compiler_error(self):
        error = "error: unknown special variable with appending linkage: llvm.global_ctors.1"
        _root, result, _argv, _ = self._run_rdc_host_coverage_probe(
            f"echo '{error}' >&2; exit 1\n"
        )

        self.assertEqual(result, f"FALSE\n{error}")

    def test_rdc_host_coverage_probe_drops_the_final_period(self):
        error = "error: unknown special variable\n1 error generated when compiling for host"
        _root, result, _argv, _ = self._run_rdc_host_coverage_probe(
            f"printf '%s.\\n' '{error}' >&2; exit 1\n"
        )

        self.assertEqual(result, f"FALSE\n{error}")

    def test_host_probe_finds_companion_rocm_profile_runtime(self):
        runtime, result, argv = self.run_host_probe(create_runtime=True)

        self.assertEqual(result, str(runtime))
        flat_argv = argv.replace("\n", " ")
        self.assertIn(f"-print-file-name={Path(runtime).name}", flat_argv)
        self.assertNotIn("-print-file-name=libclang_rt.profile_rocm-", flat_argv)

    def test_host_probe_ignores_unresolved_runtime_name(self):
        _, result, argv = self.run_host_probe(create_runtime=False)

        self.assertEqual(result, "")
        flat_argv = argv.replace("\n", " ")
        self.assertIn("-print-file-name=libclang_rt.profile_rocm.a", flat_argv)
        self.assertIn("-print-file-name=libclang_rt.profile_rocm-", flat_argv)

    def test_host_probe_finds_legacy_arch_suffixed_runtime(self):
        # Compilers built without a per-target runtime dir ship only
        # lib/linux/libclang_rt.profile_rocm-<arch>.a. Missing it links the
        # generic profile runtime's ROCm collector without its interception
        # objects, and the instrumented librccl.so fails to load.
        def reply_only_to_legacy_name(runtime):
            return (
                'case "$1" in\n'
                f"  -print-file-name={runtime.name}) printf '%s\\n' '{runtime}' ;;\n"
                '  *) printf "%s\\n" "${1#-print-file-name=}" ;;\n'
                "esac\n"
            )

        runtime, result, argv = self.run_host_probe(
            create_runtime=True,
            runtime_name=f"libclang_rt.profile_rocm-{platform.machine()}.a",
            fake_compiler_reply=reply_only_to_legacy_name,
        )

        self.assertEqual(result, str(runtime))
        flat_argv = argv.replace("\n", " ")
        self.assertIn("-print-file-name=libclang_rt.profile_rocm.a", flat_argv)
        self.assertIn(f"-print-file-name={runtime.name}", flat_argv)

    def _resolve(self, request, linker, rocm_ok, rocm_version, pretty,
                 cap_error, check=True):
        probe_call = (
            "rccl_resolve_full_coverage("
            '"${REQUEST}" "${LINKER}" "${ROCM_OK}" "${ROCM_VERSION}" '
            '"${ROCM_PRETTY}" "${CAP_ERROR}" resolved blocker)\n'
            'file(WRITE "${RESULT_FILE}" "${resolved}\\n${blocker}")\n'
        )
        return self._run_cmake_probe(
            "true\n",
            probe_call,
            extra_defs={
                "REQUEST": request,
                "LINKER": linker,
                "ROCM_OK": rocm_ok,
                "ROCM_VERSION": rocm_version,
                "ROCM_PRETTY": pretty,
                "CAP_ERROR": cap_error,
            },
            check=check,
        )

    def test_resolve_auto_enables_when_available(self):
        _root, result, _argv, completed = self._resolve(
            "AUTO", "ON", "7.15.0", "71500", "7.15.0", ""
        )

        self.assertEqual(completed.returncode, 0)
        self.assertEqual(result.splitlines()[0], "ON")
        self.assertEqual(result.splitlines()[1] if len(result.splitlines()) > 1 else "", "")

    def test_resolve_auto_falls_back_when_rocm_too_old(self):
        _root, result, _argv, completed = self._resolve(
            "AUTO", "ON", "7.1.0", "70100", "7.1.0", ""
        )

        self.assertEqual(completed.returncode, 0)
        self.assertEqual(result.splitlines()[0], "OFF")
        self.assertIn("ROCm 7.15", result)

    def test_resolve_auto_falls_back_when_device_linker_disabled(self):
        _root, result, _argv, completed = self._resolve(
            "AUTO", "OFF", "7.15.0", "71500", "7.15.0", ""
        )

        self.assertEqual(completed.returncode, 0)
        self.assertEqual(result.splitlines()[0], "OFF")
        self.assertIn("device linker is disabled", result)

    def test_resolve_auto_falls_back_when_rocm_version_unparsed(self):
        _root, result, _argv, completed = self._resolve(
            "AUTO", "ON", "", "0", "unknown", ""
        )

        self.assertEqual(completed.returncode, 0)
        self.assertEqual(result.splitlines()[0], "OFF")
        self.assertIn("could not be parsed", result)

    def test_resolve_auto_falls_back_when_compiler_lacks_coverage(self):
        cap_error = "rejected device coverage flags: unsupported"
        _root, result, _argv, completed = self._resolve(
            "AUTO", "ON", "7.15.0", "71500", "7.15.0", cap_error
        )

        self.assertEqual(completed.returncode, 0)
        self.assertEqual(result.splitlines()[0], "OFF")
        self.assertIn("does not support it", result)
        self.assertIn(cap_error, result)

    def test_resolve_on_is_fatal_when_blocked(self):
        _root, result, _argv, completed = self._resolve(
            "ON", "OFF", "7.15.0", "71500", "7.15.0", "",
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        stderr = " ".join(completed.stderr.split())
        self.assertIn(
            "ENABLE_FULL_COVERAGE=ON is unavailable because the device linker is disabled",
            stderr,
        )
        self.assertEqual(result, "")


if __name__ == "__main__":
    unittest.main()
