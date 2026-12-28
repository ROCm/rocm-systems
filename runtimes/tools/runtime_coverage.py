#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Measure Linux runtime Rust lines reached by native clients and workspace tests."""

import argparse
from contextlib import contextmanager
import csv
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
Line = tuple[Path, int]
GPU_CASES = Path(__file__).with_name("gfx1201-tests.txt")
AIS_CASE = ("cts", "gfx1201_ais_vram_file_contract")


def device_cases(gpu: bool, ais: bool) -> set[tuple[str, str]]:
    if not gpu:
        return set()
    cases = {AIS_CASE} if ais else set()
    for line in GPU_CASES.read_text().splitlines():
        if line and not line.startswith("#"):
            target, name = line.split()
            if (target, name) in cases:
                raise ValueError(f"Duplicate device test {target} {name}")
            cases.add((target, name))
    return cases


def read_lines(report: Path, root: Path) -> tuple[set[Line], set[Line]]:
    """Unify repeated records (e.g. generic instantiations) by source location."""
    mapped, hit = set(), set()
    source = None
    with report.open() as records:
        for line in records:
            if line.startswith("SF:"):
                path = Path(line[3:].rstrip("\n")).resolve()
                source = None
                if path.suffix == ".rs" and path.is_relative_to(root):
                    relative = path.relative_to(root)
                    if relative.parts[0] in {"ddi", "image", "loader", "src"}:
                        if not path.is_file():
                            raise ValueError(f"Missing source {path} in {report}")
                        source = relative
            elif line.startswith("end_of_record"):
                source = None
            elif source and line.startswith("DA:"):
                number, count, *_ = line[3:].split(",")
                location = source, int(number)
                mapped.add(location)
                if int(count) > 0:
                    hit.add(location)
    return mapped, hit


def ranges(numbers):
    for _, group in itertools.groupby(
        enumerate(sorted(numbers)), lambda pair: pair[1] - pair[0]
    ):
        run = [number for _, number in group]
        yield str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}"


def report_hsa_entries(directory: Path) -> None:
    """Count distinct instrumented HSA implementations reached by native clients."""
    entries = {}
    with (directory / "native.lcov").open() as records:
        for line in records:
            if line.startswith("FNDA:"):
                count, name = line[5:].rstrip("\n").split(",", 1)
                if name.startswith("__hsa_impl_"):
                    entries[name] = entries.get(name, False) or int(count) > 0
    if not entries:
        raise ValueError("Missing HSA implementation counters in native.lcov")
    with (directory / "hsa-entries.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["implementation", "reached"])
        for name, reached in sorted(entries.items()):
            writer.writerow([name, int(reached)])
    print(f"Native HSA implementations reached: {sum(entries.values())}/{len(entries)}")


def summarize(directory: Path, root: Path) -> None:
    mapped, native = read_lines(directory / "native.lcov", root)
    if not native:
        raise ValueError(f"No runtime hits under {root} in native.lcov")
    combined = native.copy()
    reports = sorted(directory.glob("test-*.lcov"))
    if not reports:
        raise ValueError("Missing Rust test coverage")
    for report in reports:
        _, hit = read_lines(report, root)
        if not hit:
            raise ValueError(f"No runtime hits under {root} in {report.name}")
        combined.update(mapped & hit)
    files = {}
    components = {}
    for path, number in mapped:
        files.setdefault(path, set()).add((path, number))
        component = path.parts[1] if path.parts[0] != "src" else "workspace"
        components.setdefault(component, set()).add((path, number))
    with (directory / "files.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["path", "mapped", "native", "combined", "missed", "missed_lines"]
        )
        for path, lines in sorted(files.items()):
            missing = lines - combined
            writer.writerow(
                [
                    path,
                    len(lines),
                    len(lines & native),
                    len(lines & combined),
                    len(missing),
                    " ".join(ranges(n for _, n in missing)),
                ]
            )
    with (directory / "components.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["component", "mapped", "native", "combined", "missed"])
        for name, lines in [*sorted(components.items()), ("total", mapped)]:
            count = len(lines & combined)
            writer.writerow(
                [name, len(lines), len(lines & native), count, len(lines) - count]
            )
    print(
        f"{'component':16} {'mapped':>8} {'native':>8} {'combined':>10} {'missed':>8} {'combined %':>12}"
    )
    for name, lines in [*sorted(components.items()), ("total", mapped)]:
        count = len(lines & combined)
        print(
            f"{name:16} {len(lines):8} {len(lines & native):8} {count:10} "
            f"{len(lines) - count:8} {100 * count / len(lines):12.2f}"
        )


def run(*args, cwd=ROOT, env=None, check_result=True, **kwargs):
    return subprocess.run(args, cwd=cwd, env=env, check=check_result, **kwargs)


def profile_env(env: dict, raw: Path) -> dict:
    return env | {"LLVM_PROFILE_FILE": str(raw / "%m-%p.profraw")}


def export(
    binary: Path, raw: Path, report: Path, label: str = "", *, functions: bool = False
) -> None:
    profiles = sorted(raw.rglob("*.profraw"))
    if not profiles:
        raise ValueError(f"No profiles from {label or binary}")
    merged = report.with_suffix(".profdata")
    run("llvm-profdata", "merge", "-sparse", *profiles, "-o", merged)
    with report.open("w") as output:
        run(
            "llvm-cov",
            "export",
            "-format=lcov",
            *([] if functions else ["-skip-functions"]),
            f"-instr-profile={merged}",
            binary,
            stdout=output,
        )


@contextmanager
def individual_profile(
    binary: Path, raw: Path, env: dict, label: str, mapped: set[Line] | None = None
):
    """Check one invocation before including its profiles in the parent export."""
    # The enclosing temporary directory owns this run through the final merge.
    case = Path(tempfile.mkdtemp(dir=raw))
    yield profile_env(env, case)
    report = case / "case.lcov"
    export(binary, case, report, label)
    _, hit = read_lines(report, ROOT)
    # A Rust test binary also maps test code absent from the shared image.
    if not hit or (mapped is not None and hit.isdisjoint(mapped)):
        raise ValueError(f"No runtime hits from {label}")


def run_tests(binary, cwd, env, expected, *flags):
    # libtest exits successfully even when a filter matched zero tests.
    result = run(
        binary,
        *flags,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check_result=False,
        timeout=300,
    )
    print(result.stdout, flush=True)
    result.check_returncode()
    if not re.search(
        rf"^test result: ok\. {expected} passed; 0 failed;", result.stdout, re.M
    ):
        raise ValueError(f"Expected {expected} passing tests in {binary}")


def rust_tests(directory: Path, env: dict, cases: set[tuple[str, str]]) -> None:
    pending = cases.copy()
    mapped = read_lines(directory / "native.lcov", ROOT)[0] if cases else set()
    artifacts = run(
        "cargo",
        "test",
        "--workspace",
        "--all-targets",
        "--all-features",
        "--frozen",
        "--no-run",
        "--message-format=json",
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    for i, artifact in enumerate(map(json.loads, artifacts.splitlines())):
        if (
            artifact["reason"] != "compiler-artifact"
            or not artifact["profile"]["test"]
            or not artifact["executable"]
        ):
            continue
        binary = Path(artifact["executable"])
        cwd = Path(artifact["manifest_path"]).parent

        # Listing and building must not contribute counters to the run.
        def names(*flags):
            result = run(
                binary,
                *flags,
                "--list",
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                text=True,
            )
            return {
                s.removesuffix(": test")
                for s in result.stdout.splitlines()
                if s.endswith(": test")
            }

        ignored = names("--ignored")
        enabled = names() - ignored
        target = artifact["target"]["name"]
        extra = sorted(name for name in ignored if (target, name) in cases)
        print(f"{binary.name}: {len(enabled)} enabled, {len(extra)} opt-in", flush=True)
        for name in sorted(ignored.difference(extra)):
            print(f"Excluded ignored test {name}", flush=True)
        if not enabled and not extra:
            continue
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            raw = Path(tmp)
            if enabled:
                run_tests(
                    binary, cwd, profile_env(env, raw), len(enabled), "--test-threads=1"
                )
            # Some tests own process-wide HSA state and require a fresh process.
            for name in extra:
                with individual_profile(binary, raw, env, name, mapped) as profile:
                    run_tests(binary, cwd, profile, 1, "--ignored", "--exact", name)
                pending.remove((target, name))
            export(binary, raw, directory / f"test-{i}-{binary.name}.lcov")

    if pending:
        raise ValueError(f"Missing requested device tests: {sorted(pending)}")


def collect(
    directory: Path,
    gpu: bool,
    compare: bool,
    stopped: bool,
    ais: Path | None,
    workloads: list[Path],
) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    build = directory / "build"
    lib = build / "lib"
    env = os.environ.copy()
    for key in (
        "LD_PRELOAD",
        "HSA_TOOLS_LIB",
        "CARGO_ENCODED_RUSTFLAGS",
        "AMDF_REQUIRE_GPU",
        "AMDF_REQUIRE_KERNEL_SDMA",
        "ROCDDI_CTS_AIS_DIR",
    ):
        env.pop(key, None)
    env.update(
        RUSTFLAGS="-C instrument-coverage",
        CARGO_TARGET_DIR=str(directory / "tests"),
        LLVM_PROFILE_FILE=str(directory / "build-%m.profraw"),
    )
    if ais:
        env["ROCDDI_CTS_AIS_DIR"] = str(ais.resolve(strict=True))
    home = Path(env.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    run(
        "cmake",
        "-G",
        "Ninja",
        "-S",
        ROOT,
        "-B",
        build,
        "-DCMAKE_BUILD_TYPE=Debug",
        f"-DROCM_RUNTIMES_CARGO_HOME={home}",
        env=env,
    )
    run("cmake", "--build", build, "--parallel", env=env)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        raw = Path(tmp)
        image = lib / "libhsa-runtime64.so.1"
        profile = profile_env(env, raw)
        if gpu:
            profile["AMDF_REQUIRE_GPU"] = "1"
            profile["AMDF_REQUIRE_KERNEL_SDMA"] = "1"
        # Prefer the staged SONAME over installed copies. Keep the comparison
        # script's original search path for HIP and its reference runtime.
        search = env.get("LD_LIBRARY_PATH")
        staged = profile | {
            "LD_LIBRARY_PATH": f"{lib}:{search}" if search else str(lib)
        }
        # Keep the static smoke and build helpers out of the shared image profile.
        run(
            "ctest",
            "--test-dir",
            build,
            "-L",
            "abi",
            "-E",
            r"^amdf\.smoke\.static$",
            "--output-on-failure",
            "--output-junit",
            directory / "ctest.xml",
            "--no-tests=error",
            "--timeout",
            "180",
            env=staged,
        )
        if gpu:
            run(
                "bash",
                "ddi/libhsa/tests/gpu/run_gpu_smokes.sh",
                lib,
                "--stopped-pc-sampling" if stopped else "--skip-pc-sampling",
                env=profile,
            )
            run("bash", "ddi/libamdf/examples/run_gfx1201.sh", lib, env=profile)
        if compare:
            run(
                "bash",
                "ddi/libhsa/tests/gpu/run_kernel_comparison.sh",
                image,
                env=profile,
            )
        for workload in workloads:
            with individual_profile(image, raw, staged, str(workload)) as custom:
                run(workload, lib, env=custom)
        export(image, raw, directory / "native.lcov", functions=True)
        report_hsa_entries(directory)
    rust_tests(directory, env, device_cases(gpu, ais is not None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="new directory for builds and reports"
    )
    parser.add_argument(
        "--gfx1201",
        action="store_true",
        help="run hardware probes and the listed GFX1201 Rust tests",
    )
    parser.add_argument(
        "--stopped-pc-sampling",
        action="store_true",
        help="acquire and retire stopped sampling sessions without starting a trace",
    )
    parser.add_argument(
        "--compare-kernel",
        action="store_true",
        help="also compare HIP dispatch with installed ROCr",
    )
    parser.add_argument(
        "--ais-dir",
        type=Path,
        help="opt into the AIS transfer test on configured P2P storage",
    )
    parser.add_argument(
        "--native",
        type=Path,
        action="append",
        default=[],
        help="additional executable, passed the staged library directory",
    )
    args = parser.parse_args()
    if (
        args.compare_kernel or args.ais_dir or args.stopped_pc_sampling
    ) and not args.gfx1201:
        parser.error("hardware options require --gfx1201")
    directory = args.output.resolve()
    collect(
        directory,
        args.gfx1201,
        args.compare_kernel,
        args.stopped_pc_sampling,
        args.ais_dir,
        [path.resolve(strict=True) for path in args.native],
    )
    summarize(directory, ROOT)


if __name__ == "__main__":
    main()
