#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# code_coverage.py -- LLVM source-based code coverage for librocdecode (Linux only).
#
# Subcommands:
#   --check   Verify ROCM_PATH, the LLVM coverage tools and the profile runtime.
#   build     Configure, build and install an instrumented librocdecode into
#             ROCM_PATH. This REPLACES the installed library until the regular
#             build is reinstalled.
#   run       Run test phases against the installed instrumented library, one
#             profile directory per phase, then report on the run.
#   report    Merge one or more run directories into a combined report. Runs are
#             only mergeable when they used the same instrumented library.
#
# Each phase is a validate.sh invocation with LLVM_PROFILE_FILE pointing at the
# phase's own directory, so coverage measures exactly what /validate runs. The
# report gives merged per-area coverage and, per phase, the lines it covers alone
# and the lines no other phase covers (what dropping the phase would lose).
#
# The instrumented library is copied into each run directory, so a run can be
# reported on or merged later, after the regular library has been reinstalled.
#
# Python 3.6 compatible: no capture_output=/text= in subprocess calls.

import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent  # .../test
PROJECT_ROOT = SCRIPT_DIR.parent  # .../rocdecode
ROCM = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
LLVM_BIN = ROCM / "lib" / "llvm" / "bin"
PROFDATA = LLVM_BIN / "llvm-profdata"
LLVM_COV = LLVM_BIN / "llvm-cov"
# Absolute: run dirs under it are exported to the tests as LLVM_PROFILE_FILE, and CTest
# and the conformance script start the samples from other working directories.
COV_BASE = Path(
    os.path.abspath(
        os.path.expanduser(
            os.environ.get(
                "ROCDECODE_COVERAGE_DIR", str(Path.home() / "rocDecode_coverage")
            )
        )
    )
)
DEFAULT_BUILD_DIR = COV_BASE / "build"
REGULAR_BUILD_DIR = PROJECT_ROOT / "build"
# Copy of src/ as compiled into the instrumented library. llvm-cov show reads source
# text from disk, so rendering an old run from an edited or switched checkout would
# put its hit counts on the wrong lines; reports render from this copy instead.
SNAPSHOT = "sources"
SNAPSHOT_SHA = "lib_sha256"
PROVENANCE = "provenance"
INSTALLED_LIB = ROCM / "lib" / "librocdecode.so"
VIDEODECODE = PROJECT_ROOT / "samples" / "videoDecode" / "build" / "videodecode"
COV_FLAGS = "-fprofile-instr-generate -fcoverage-mapping"
# Where validate.sh looks for conformance streams (same variable, default and folders).
# Absolute, and passed to each phase in that form: validate.sh changes into
# test/testScripts before it looks for the streams.
CONFORMANCE_DIR = Path(
    os.path.abspath(
        os.path.expanduser(
            os.environ.get(
                "ROCDECODE_CONFORMANCE_DIR", str(Path.home() / "rocDecodeConformance")
            )
        )
    )
)
CONFORMANCE_CODECS = [
    ("AVC", "AvcConformance"),
    ("AV1", "Av1Conformance"),
    ("HEVC", "HevcConformance"),
    ("VP9", "Vp9Conformance"),
]

AREA_ORDER = [
    "Parser: AVC",
    "Parser: HEVC",
    "Parser: AV1",
    "Parser: VP9",
    "Parser: common",
    "Decoder core",
    "VA-API backend",
    "Bitstream reader",
    "API tracing",
    "Common",
]
METRICS = ["lines", "functions", "branches"]


class CoverageError(Exception):
    pass


# --- helpers -----------------------------------------------------------------


def run_checked(cmd, **kw):
    """Run a command, streaming its output; raise CoverageError on failure."""
    rc = subprocess.call([str(c) for c in cmd], **kw)
    if rc != 0:
        raise CoverageError(
            "command failed (exit %d): %s" % (rc, " ".join(str(c) for c in cmd))
        )


def run_output(cmd):
    """Run a command and return its stdout as text."""
    return subprocess.check_output([str(c) for c in cmd], universal_newlines=True)


def run_to_file(cmd, path):
    with open(str(path), "w") as f:
        rc = subprocess.call([str(c) for c in cmd], stdout=f)
    if rc != 0:
        raise CoverageError(
            "command failed (exit %d): %s" % (rc, " ".join(str(c) for c in cmd))
        )


def lib_sha(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_instrumented(path):
    # A failed inspection must not pass for "not instrumented": restore would then
    # report the regular library as reinstalled without having checked it.
    try:
        return "__llvm_prf_cnts" in run_output(["readelf", "-S", path])
    except (OSError, subprocess.CalledProcessError) as e:
        raise CoverageError("cannot inspect %s with readelf: %s" % (path, e))


def git_provenance():
    """Return (HEAD, number of changed files under api/ and src/), or blanks outside git."""
    git = ["git", "-C", PROJECT_ROOT]
    try:
        head = run_output(git + ["rev-parse", "HEAD"]).strip()
        dirty = len(
            run_output(git + ["status", "--porcelain", "--", "api", "src"]).splitlines()
        )
    except (OSError, subprocess.CalledProcessError):
        head, dirty = "", ""
    return head, dirty


def read_meta(run_dir):
    meta = {}
    with open(str(run_dir / "meta.txt")) as f:
        for line in f:
            if "=" in line:
                key, value = line.rstrip("\n").split("=", 1)
                meta.setdefault(key, value)
    return meta


def new_dir(prefix):
    COV_BASE.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # mkdtemp keeps two runs started in the same second apart.
    return Path(tempfile.mkdtemp(prefix="%s%s." % (prefix, stamp), dir=str(COV_BASE)))


def merge_profiles(inputs, output):
    run_checked([PROFDATA, "merge", "-sparse"] + list(inputs) + ["-o", output])


# --- check / build -----------------------------------------------------------


def check_tools():
    if not os.access(str(LLVM_BIN / "amdclang++"), os.X_OK):
        raise CoverageError("amdclang++ not found under %s (set ROCM_PATH)" % LLVM_BIN)
    for tool in (PROFDATA, LLVM_COV):
        if not os.access(str(tool), os.X_OK):
            raise CoverageError("%s not found" % tool)
    if not glob.glob(
        str(
            ROCM
            / "lib/llvm/lib/clang/*/lib/x86_64-unknown-linux-gnu/libclang_rt.profile.a"
        )
    ):
        raise CoverageError(
            "libclang_rt.profile.a not found under %s/lib/llvm/lib/clang "
            "(no profile runtime)" % ROCM
        )
    if shutil.which("readelf") is None:
        raise CoverageError("readelf not found (binutils)")
    print(
        "Using ROCM_PATH=%s (amdclang++, llvm-profdata, llvm-cov, profile runtime found)"
        % ROCM
    )


def has_streams(codec_dir):
    """The conformance script needs Streams/ with at least one stream and an MD5/ file
    for each; anything else makes it stop before decoding."""
    streams, md5 = codec_dir / "Streams", codec_dir / "MD5"
    if not streams.is_dir() or not md5.is_dir():
        return False
    count = lambda d: sum(1 for p in d.iterdir() if p.is_file())
    num_streams = count(streams)
    return num_streams > 0 and count(md5) == num_streams


def conformance_codecs():
    """Return (present, missing) codec names under CONFORMANCE_DIR; a codec folder
    without usable streams counts as missing."""
    present, missing = [], []
    for codec, folder in CONFORMANCE_CODECS:
        (present if has_streams(CONFORMANCE_DIR / folder) else missing).append(codec)
    return present, missing


def report_conformance():
    present, missing = conformance_codecs()
    if not present:
        print(
            "WARNING: no conformance streams under %s (ROCDECODE_CONFORMANCE_DIR); "
            "'run' needs them unless --skip-conformance is given" % CONFORMANCE_DIR
        )
    elif missing:
        print(
            "WARNING: conformance streams under %s: %s found, %s missing; the missing "
            "codecs' coverage would be understated"
            % (CONFORMANCE_DIR, ", ".join(present), ", ".join(missing))
        )
    else:
        print("Conformance streams found for all codecs under %s" % CONFORMANCE_DIR)
    return present, missing


def check_build_cache(build_dir):
    """Refuse a build dir configured for another ROCm install or from another checkout.

    CMakeLists.txt caches ROCM_PATH without FORCE and sets CMAKE_INSTALL_PREFIX only on
    the first configure, so a build dir reused after ROCM_PATH changes keeps the old
    tree: building would install the instrumented library over the previous ROCm
    install, and CTest would run against it. The compiler is derived from ROCM_PATH on
    that first configure, so checking these two covers it as well.
    """
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        return
    cache = {}
    with open(str(cache_path)) as f:
        for line in f:
            if line.startswith(("#", "//")) or "=" not in line:
                continue
            key, value = line.rstrip("\n").split("=", 1)
            cache[key.split(":", 1)[0]] = value
    # The default build dir is shared by every checkout, so one configured from another
    # checkout would be built, and reported, against that checkout's sources.
    home = cache.get("CMAKE_HOME_DIRECTORY")
    if home and Path(home).resolve() != PROJECT_ROOT.resolve():
        raise CoverageError(
            "%s was configured from %s, not this checkout (%s). Delete it or pass a "
            "fresh --build-dir." % (build_dir, home, PROJECT_ROOT)
        )
    for key in ("ROCM_PATH", "CMAKE_INSTALL_PREFIX"):
        value = cache.get(key)
        if value and Path(value).resolve() != ROCM.resolve():
            raise CoverageError(
                "%s was configured with %s=%s, but ROCM_PATH is %s; reusing it would "
                "build and install against %s. Delete %s or pass a fresh --build-dir."
                % (build_dir, key, value, ROCM, value, build_dir)
            )


def cmd_build(args):
    check_tools()
    if not os.access(str(ROCM), os.W_OK):
        raise CoverageError(
            "ROCM_PATH=%s is not writable; the instrumented library installs there"
            % ROCM
        )
    build_dir = Path(args.build_dir)
    check_build_cache(build_dir)
    # Debug for accurate line attribution (-O0). Coverage flags go in through the cache
    # rather than CMakeLists.txt; the host decoder is left out so the only instrumented
    # module is librocdecode.
    run_checked(
        [
            "cmake",
            "-S",
            PROJECT_ROOT,
            "-B",
            build_dir,
            "-DCMAKE_BUILD_TYPE=Debug",
            "-DENABLE_EXTENDED_TESTS=ON",
            "-DROCDECODE_ENABLE_HOST_DECODER=OFF",
            "-DCMAKE_CXX_FLAGS=" + COV_FLAGS,
            "-DCMAKE_SHARED_LINKER_FLAGS=-fprofile-instr-generate",
        ]
    )
    run_checked(["make", "-j", "-C", build_dir])
    run_checked(["make", "-C", build_dir, "install"])
    lib = INSTALLED_LIB.resolve()
    if not is_instrumented(lib):
        raise CoverageError("installed %s is not instrumented" % INSTALLED_LIB)
    snapshot_sources(build_dir / SNAPSHOT)
    # Ties the snapshot to the library built with it: another build dir may install
    # a different library into the same ROCM_PATH later.
    with open(str(build_dir / SNAPSHOT / SNAPSHOT_SHA), "w") as f:
        f.write(lib_sha(lib) + "\n")
    # The checkout the snapshot was taken from, for the report: run may come later,
    # from a changed checkout.
    head, dirty = git_provenance()
    with open(str(build_dir / SNAPSHOT / PROVENANCE), "w") as f:
        f.write("git_head=%s\ngit_dirty=%s\n" % (head, dirty))
    print("Instrumented librocdecode installed: %s" % lib)


def snapshot_sources(dest):
    if dest.exists():
        shutil.rmtree(str(dest))
    shutil.copytree(str(PROJECT_ROOT / "src"), str(dest / "src"))


def cmd_restore(args):
    """Reinstall the regular library over the instrumented one, and verify it."""
    if not os.access(str(ROCM), os.W_OK):
        raise CoverageError("ROCM_PATH=%s is not writable" % ROCM)
    build_dir = Path(args.build_dir)
    # The regular build dir has the same stale-cache trap as the coverage one: if it
    # was configured for another ROCm, it would restore that tree and leave this one
    # instrumented.
    check_build_cache(build_dir)
    run_checked(
        ["cmake", "-S", PROJECT_ROOT, "-B", build_dir, "-DENABLE_EXTENDED_TESTS=ON"]
    )
    run_checked(["make", "-j", "-C", build_dir])
    run_checked(["make", "-C", build_dir, "install"])
    lib = INSTALLED_LIB.resolve()
    if is_instrumented(lib):
        raise CoverageError(
            "%s is still instrumented after reinstalling from %s" % (lib, build_dir)
        )
    print("Regular librocdecode restored: %s" % lib)


# --- run ---------------------------------------------------------------------


def check_library_path(lib):
    """Every sample, CTest's included, must load the library being measured; an
    LD_LIBRARY_PATH entry holding another librocdecode would silently produce empty
    profiles."""
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        candidate = Path(entry or ".") / "librocdecode.so.1"
        if candidate.exists() and candidate.resolve() != lib:
            raise CoverageError(
                "LD_LIBRARY_PATH entry %s has another librocdecode (%s); the tests would "
                "load it instead of %s" % (entry or ".", candidate.resolve(), lib)
            )


def check_samples_load(lib):
    """The samples must load the library being measured; an LD_LIBRARY_PATH pointing
    at another install would silently produce empty profiles."""
    loaded = None
    for line in run_output(["ldd", VIDEODECODE]).splitlines():
        if "librocdecode.so" in line and "=>" in line:
            loaded = line.split("=>")[1].split()[0]
    if loaded is None or Path(loaded).resolve() != lib:
        raise CoverageError(
            "videodecode loads '%s', not %s (check LD_LIBRARY_PATH and "
            "samples/*/build ROCM_PATH)" % (loaded, lib)
        )


def run_phase(run_dir, name, validate_args, build_dir, incomplete=False):
    raw_dir = run_dir / "raw" / name
    raw_dir.mkdir(parents=True)
    print("=== Coverage phase: %s ===" % name, flush=True)
    env = dict(os.environ)
    # %4m: online merge into a pool of 4 files per instrumented module, so hundreds of
    # decode processes do not each leave a raw profile behind.
    env["LLVM_PROFILE_FILE"] = str(raw_dir / "rocdecode-%4m.profraw")
    env["ROCDECODE_CONFORMANCE_DIR"] = str(CONFORMANCE_DIR)
    cmd = [
        str(SCRIPT_DIR / "validate.sh"),
        "--build-dir",
        str(build_dir),
    ] + validate_args
    with open(str(run_dir / "logs" / (name + ".log")), "w") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = proc.wait()
    status = "FAILED" if rc != 0 else ("INCOMPLETE" if incomplete else "PASSED")
    with open(str(run_dir / "meta.txt"), "a") as f:
        f.write("phase_%s=%s\n" % (name, status))
    raws = sorted(raw_dir.glob("*.profraw"))
    if not raws:
        print("WARNING: phase %s produced no profile data" % name, file=sys.stderr)
        return status
    merge_profiles(raws, run_dir / "profdata" / (name + ".profdata"))
    return status


def cmd_run(args):
    check_tools()
    missing = []
    if not args.skip_conformance:
        # validate.sh only warns about missing streams (and still exits 0), which
        # would record an empty conformance phase as PASSED. Stop here instead.
        present, missing = report_conformance()
        if not present:
            raise CoverageError(
                "no conformance streams found under %s; set ROCDECODE_CONFORMANCE_DIR "
                "to the folder holding AvcConformance, Av1Conformance, HevcConformance "
                "and Vp9Conformance, or pass --skip-conformance" % CONFORMANCE_DIR
            )
    build_dir = Path(args.build_dir)
    if not build_dir.is_dir():
        raise CoverageError(
            "instrumented build dir not found: %s (run 'code_coverage.py build' first)"
            % build_dir
        )
    check_build_cache(build_dir)
    if not INSTALLED_LIB.exists():
        raise CoverageError("%s not found" % INSTALLED_LIB)
    lib = INSTALLED_LIB.resolve()
    if not is_instrumented(lib):
        raise CoverageError(
            "%s is not instrumented (run 'code_coverage.py build' first)" % lib
        )
    lib_digest = lib_sha(lib)
    snapshot_sha = build_dir / SNAPSHOT / SNAPSHOT_SHA
    if snapshot_sha.is_file():
        built = snapshot_sha.read_text().strip()
        if built != lib_digest:
            # The installed library came from another build dir (or a rebuild of this
            # one from changed sources was not installed): this dir's sources and tests
            # do not match it.
            raise CoverageError(
                "the installed %s was not built from %s (its source snapshot belongs to "
                "a different library); run 'code_coverage.py build --build-dir %s' first"
                % (lib, build_dir, build_dir)
            )
    check_library_path(lib)
    # Only conformance runs samples/videoDecode/build; CTest builds its own samples.
    if not args.skip_conformance:
        if not os.access(str(VIDEODECODE), os.X_OK):
            raise CoverageError(
                "samples not built: %s (run test/build_samples.sh)" % VIDEODECODE
            )
        check_samples_load(lib)

    phases = []
    if not args.skip_ctest:
        phases.append(("ctest", ["--skip-conformance"]))
    if not args.skip_conformance:
        if args.mem_type is None:
            phases.append(("conformance", ["--skip-ctest"]))
        else:
            for mt in args.mem_type:
                phases.append(
                    ("conformance_m%d" % mt, ["--skip-ctest", "--mem-type", str(mt)])
                )
    if not phases:
        raise CoverageError("nothing to run")

    run_dir = new_dir("")
    (run_dir / "logs").mkdir()
    (run_dir / "profdata").mkdir()
    shutil.copy2(str(lib), str(run_dir / "librocdecode.so"))
    if snapshot_sha.is_file() and (build_dir / SNAPSHOT / "src").is_dir():
        shutil.copytree(str(build_dir / SNAPSHOT), str(run_dir / SNAPSHOT))
        snapshot_from = "build"
    else:
        # A build dir from before snapshots (or their library digest) existed: the
        # checkout is the best copy left.
        print(
            "WARNING: %s has no source snapshot tied to the installed library; copying "
            "the current src/, which is only right if it has not changed since the "
            "build" % build_dir,
            file=sys.stderr,
        )
        snapshot_sources(run_dir / SNAPSHOT)
        snapshot_from = "run"
    # The snapshot's checkout when it came from build (recorded then); otherwise this one.
    head, dirty = git_provenance()
    provenance = run_dir / SNAPSHOT / PROVENANCE
    if snapshot_from == "build" and provenance.is_file():
        recorded = dict(
            line.split("=", 1)
            for line in provenance.read_text().splitlines()
            if "=" in line
        )
        head, dirty = recorded.get("git_head", ""), recorded.get("git_dirty", "")
    with open(str(run_dir / "meta.txt"), "w") as f:
        f.write("date=%s\n" % datetime.datetime.now().isoformat(timespec="seconds"))
        f.write("source_root=%s\n" % PROJECT_ROOT)
        f.write("source_snapshot=%s\n" % snapshot_from)
        f.write("git_head=%s\n" % head)
        f.write("git_dirty=%s\n" % dirty)
        f.write("rocm_path=%s\n" % ROCM)
        f.write("lib_sha256=%s\n" % lib_digest)
        if not args.skip_conformance:
            f.write("conformance_dir=%s\n" % CONFORMANCE_DIR)
        # Per phase, so a merge only lets runs of the same phase fill in codecs
        # (streams decoded with -m 1 do not complete the -m 0 phase).
        for name, _ in phases:
            if name.startswith("conformance"):
                f.write("missing_%s=%s\n" % (name, ",".join(missing)))
    print("Coverage run directory: %s" % run_dir, flush=True)

    statuses = [
        (
            name,
            run_phase(
                run_dir,
                name,
                vargs,
                build_dir,
                incomplete=name.startswith("conformance") and bool(missing),
            ),
        )
        for name, vargs in phases
    ]

    profiles = sorted((run_dir / "profdata").glob("*.profdata"))
    if not profiles:
        raise CoverageError("no profile data collected in %s" % run_dir)
    merge_profiles(profiles, run_dir / "total.profdata")
    generate_report(
        run_dir,
        run_dir / "librocdecode.so",
        run_dir / "total.profdata",
        run_dir / "profdata",
        PROJECT_ROOT,
    )
    print("Phase results (test pass/fail, independent of coverage):")
    for name, status in statuses:
        print("  %s=%s" % (name, status))
    if missing:
        print(
            "WARNING: conformance ran without %s streams; their coverage is understated"
            % ", ".join(missing)
        )


# --- report (merge runs) -----------------------------------------------------


def original_runs(run_dir):
    """The coverage runs whose counters run_dir holds: itself for a run, the runs it
    was merged from (following merges of merges) for a merged report."""
    merged = read_meta_all(run_dir / "meta.txt").get("merged_run", [])
    if not merged:
        return {run_dir}
    runs = set()
    for m in merged:
        p = Path(m)
        # A listed run that has since been deleted still counts by its path.
        runs |= original_runs(p) if (p / "meta.txt").is_file() else {p}
    return runs


def cmd_report(args):
    check_tools()
    runs = []
    for r in args.runs:
        p = Path(r).resolve()
        if p not in runs:  # a run listed twice would have its counters summed twice
            runs.append(p)

    sha = src_root = None
    for r in runs:
        if not (r / "meta.txt").is_file() or not (r / "librocdecode.so").is_file():
            raise CoverageError("not a coverage run directory: %s" % r)
        meta = read_meta(r)
        if sha is None:
            sha, src_root = meta.get("lib_sha256"), Path(
                meta.get("source_root", str(PROJECT_ROOT))
            )
        elif meta.get("lib_sha256") != sha:
            raise CoverageError(
                "%s used a different instrumented library; runs from different "
                "builds cannot be merged" % r
            )

    # A merged report sums its runs' counters, so giving it along with one of those
    # runs (or with another merge sharing a run) would count that run twice.
    originals, owner = [], {}
    for r in runs:
        for o in sorted(original_runs(r)):
            if o in owner:
                raise CoverageError(
                    "run %s is in both %s and %s; each run can be counted only once"
                    % (o, owner[o], r)
                )
            owner[o] = r
            originals.append(o)

    if args.out:
        out = Path(args.out)
        # Leftover profiles in out/profdata would be merged into this report.
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise CoverageError(
                "--out %s exists and is not an empty directory; pass a new or empty one"
                % out
            )
    else:
        out = new_dir("merged_")
    (out / "profdata").mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(runs[0] / "librocdecode.so"), str(out / "librocdecode.so"))
    # Runs with the same library were compiled from the same sources.
    if (runs[0] / SNAPSHOT / "src").is_dir():
        shutil.copytree(str(runs[0] / SNAPSHOT), str(out / SNAPSHOT))
    with open(str(out / "meta.txt"), "w") as f:
        # The original runs, so merging this report again can still find overlaps.
        for o in originals:
            f.write("merged_run=%s\n" % o)
        f.write("lib_sha256=%s\n" % sha)
        f.write("source_root=%s\n" % src_root)
        # Each run's details and phase results, for the dashboard (first run's details lead).
        for r in runs:
            with open(str(r / "meta.txt")) as m:
                f.writelines(
                    line
                    for line in m
                    if line.split("=", 1)[0]
                    in (
                        "date",
                        "git_head",
                        "git_dirty",
                        "rocm_path",
                        "conformance_dir",
                    )
                    or line.startswith(("phase_", "missing_"))
                )

    # Same-named phases are summed across runs; the total is the sum of everything.
    names = sorted(
        set(p.stem for r in runs for p in (r / "profdata").glob("*.profdata"))
    )
    if not names:
        raise CoverageError("no phase profiles in the given runs")
    for name in names:
        inputs = [
            r / "profdata" / (name + ".profdata")
            for r in runs
            if (r / "profdata" / (name + ".profdata")).is_file()
        ]
        merge_profiles(inputs, out / "profdata" / (name + ".profdata"))
    merge_profiles(
        sorted((out / "profdata").glob("*.profdata")), out / "total.profdata"
    )
    generate_report(
        out, out / "librocdecode.so", out / "total.profdata", out / "profdata", src_root
    )


# --- report generation -------------------------------------------------------

# Phases are listed (and colored on the dashboard) in this order; unknown names follow.
PHASE_ORDER = [
    "ctest",
    "conformance",
    "conformance_m0",
    "conformance_m1",
    "conformance_m2",
    "stability",
]


def phase_key(name):
    return (PHASE_ORDER.index(name) if name in PHASE_ORDER else len(PHASE_ORDER), name)


def generate_report(out, lib, total, phase_dir, src_root):
    """Writes summary.txt, dashboard.html, html/, rocdecode.lcov and phase_contribution.csv into OUT."""
    # src: the paths recorded in the library, used for grouping and file links.
    # cov: the llvm-cov arguments that select those files and read their text from the
    # run's snapshot (reported file names keep the recorded paths).
    src = Path(src_root) / "src"
    snapshot = out / SNAPSHOT
    if (snapshot / "src").is_dir():
        cov = ["-path-equivalence=%s,%s" % (src_root, snapshot), snapshot / "src"]
    else:
        print(
            "WARNING: %s has no source snapshot; the HTML line view uses the current "
            "checkout, which is wrong if the sources changed since the run" % out,
            file=sys.stderr,
        )
        cov = [src]
    profile = "-instr-profile=%s" % total
    run_to_file(
        [LLVM_COV, "export", "-summary-only", profile, lib] + cov,
        out / "total_summary.json",
    )
    # Per-line data for each phase, to work out what each phase covers that no other does.
    phase_lcovs = []
    for p in sorted(phase_dir.glob("*.profdata"), key=lambda q: phase_key(q.stem)):
        lcov = phase_dir / (p.stem + ".lcov")
        run_to_file(
            [LLVM_COV, "export", "-format=lcov", "-instr-profile=%s" % p, lib] + cov,
            lcov,
        )
        phase_lcovs.append((p.stem, lcov))
    run_checked(
        [
            LLVM_COV,
            "show",
            "-format=html",
            "-show-branches=count",
            profile,
            lib,
        ]
        + cov
        + [
            "-output-dir=%s" % (out / "html"),
            "-project-title=rocDecode",
        ]
    )
    run_to_file(
        [LLVM_COV, "export", "-format=lcov", profile, lib] + cov, out / "rocdecode.lcov"
    )

    with open(str(out / "total_summary.json")) as f:
        summary = json.load(f)
    contrib = contribution(src, phase_lcovs) if phase_lcovs else None
    meta = read_meta_all(out / "meta.txt")
    # A phase that failed before writing a profile has a result but no lcov; keep it
    # visible instead of dropping it from the report.
    names = set(contrib["names"]) if contrib else set()
    no_data = sorted(
        (k[len("phase_") :] for k in meta if k.startswith("phase_")),
        key=phase_key,
    )
    no_data = [n for n in no_data if n not in names]
    text = summarize(src, summary, contrib, out / "phase_contribution.csv")
    if no_data:
        text += "Phases without coverage data (no profile written): %s\n" % ", ".join(
            "%s (%s)" % (n, phase_status(n, meta, {})) for n in no_data
        )
    with open(str(out / "summary.txt"), "w") as f:
        f.write(text)
    write_dashboard(out / "dashboard.html", src, summary, contrib, meta, no_data)
    print(text)
    print("Dashboard:          %s" % (out / "dashboard.html"))
    print("HTML report:        %s" % (out / "html" / "index.html"))
    print("lcov:               %s" % (out / "rocdecode.lcov"))
    print("Phase contribution: %s" % (out / "phase_contribution.csv"))


def read_meta_all(path):
    """meta.txt as {key: [values]}; merged runs repeat keys."""
    meta = {}
    with open(str(path)) as f:
        for line in f:
            if "=" in line:
                key, value = line.rstrip("\n").split("=", 1)
                meta.setdefault(key, []).append(value)
    return meta


def area_of(rel_path):
    parts = rel_path.split(os.sep)
    top = parts[0]
    name = parts[-1]
    if top == "parser":
        for prefix, area in (
            ("avc", "Parser: AVC"),
            ("hevc", "Parser: HEVC"),
            ("av1", "Parser: AV1"),
            ("vp9", "Parser: VP9"),
        ):
            if name.startswith(prefix):
                return area
        return "Parser: common"
    if top == "rocdecode":
        return (
            "VA-API backend"
            if len(parts) > 2 and parts[1] == "vaapi"
            else "Decoder core"
        )
    if top == "bit_stream_reader":
        return "Bitstream reader"
    if top == "amd_detail":
        return "API tracing"
    return "Common"


def source_files(summary, src_dir):
    """(path relative to src/, summary) for each file under src/."""
    for entry in summary["data"][0]["files"]:
        rel = os.path.relpath(entry["filename"], str(src_dir))
        if not rel.startswith(".."):
            yield rel, entry["summary"]


def area_summary(summary, src_dir):
    """Return {area: {metric: [covered, count], 'files': n}} plus a 'Total' entry."""
    areas = {}
    for rel, s in source_files(summary, src_dir):
        for key in (area_of(rel), "Total"):
            acc = areas.setdefault(
                key, dict([(m, [0, 0]) for m in METRICS] + [("files", 0)])
            )
            acc["files"] += 1
            for m in METRICS:
                acc[m][0] += s[m]["covered"]
                acc[m][1] += s[m]["count"]
    return areas


def load_lcov(path, src_dir):
    """Return ({(file, line)}, {(file, line)}): instrumented lines and covered lines."""
    lines, covered = set(), set()
    rel = None
    with open(str(path)) as f:
        for raw in f:
            if raw.startswith("SF:"):
                rel = os.path.relpath(raw[3:].strip(), str(src_dir))
                if rel.startswith(".."):
                    rel = None
            elif raw.startswith("DA:") and rel is not None:
                fields = raw[3:].strip().split(",")
                key = (rel, int(fields[0]))
                lines.add(key)
                if int(fields[1]) > 0:
                    covered.add(key)
    return lines, covered


def by_area(keys):
    counts = {"Total": 0}
    for rel, _ in keys:
        area = area_of(rel)
        counts[area] = counts.get(area, 0) + 1
        counts["Total"] += 1
    return counts


def contribution(src_dir, phase_lcovs):
    # Line-level sets per phase. A phase's unique lines are the ones no other phase
    # covers: what the merged coverage would lose if that phase were dropped.
    names, covered = [], []
    instrumented = set()
    for name, path in phase_lcovs:
        lines, cov = load_lcov(path, src_dir)
        instrumented |= lines
        names.append(name)
        covered.append(cov)
    union = set().union(*covered)
    unique = []
    for i, cov in enumerate(covered):
        others = set().union(*[c for j, c in enumerate(covered) if j != i])
        unique.append(cov - others)
    shared = set(k for k in union if sum(1 for c in covered if k in c) > 1)
    return {
        "names": names,
        "instrumented": by_area(instrumented),
        "merged": by_area(union),
        "shared": by_area(shared),
        "alone": [by_area(c) for c in covered],
        "unique": [by_area(u) for u in unique],
    }


def pct(covered, count):
    return "    n/a" if count == 0 else "%6.1f%%" % (100.0 * covered / count)


def summarize(src_dir, summary, contrib, csv_path):
    total = area_summary(summary, src_dir)
    rows = [a for a in AREA_ORDER if a in total] + ["Total"]
    width = max(len(r) for r in rows) + 2
    out = [""]

    out.append("rocDecode code coverage (merged)")
    header = "%-*s %8s %16s %8s %8s" % (
        width,
        "Area",
        "Lines",
        "(covered/total)",
        "Funcs",
        "Branches",
    )
    out += [header, "-" * len(header)]
    for r in rows:
        a = total[r]
        if r == "Total":
            out.append("-" * len(header))
        out.append(
            "%-*s %8s %16s %8s %8s"
            % (
                width,
                r,
                pct(*a["lines"]),
                "(%d/%d)" % tuple(a["lines"]),
                pct(*a["functions"]),
                pct(*a["branches"]),
            )
        )
    if contrib:
        out += phase_contribution(contrib, rows, width, csv_path)
    out.append("")
    return "\n".join(out) + "\n"


def phase_contribution(c, rows, width, csv_path):
    names = c["names"]
    inst, merged, shared = (
        c["instrumented"]["Total"],
        c["merged"]["Total"],
        c["shared"]["Total"],
    )
    out = ["", "Phase contribution (lines; unique = covered by no other phase)"]
    col = max(10, max(len(n) for n in names) + 2)
    header = "%-*s %14s %10s %18s" % (
        col,
        "Phase",
        "Covered alone",
        "Unique",
        "Unique % of merged",
    )
    out += [header, "-" * len(header)]
    for i, name in enumerate(names):
        u = c["unique"][i]["Total"]
        out.append(
            "%-*s %14s %10d %18s"
            % (col, name, pct(c["alone"][i]["Total"], inst), u, pct(u, merged))
        )
    out.append("-" * len(header))
    out.append(
        "%-*s %14s %10d %18s"
        % (col, "shared (2+)", pct(shared, inst), shared, pct(shared, merged))
    )
    out.append("%-*s %14s %10d" % (col, "merged", pct(merged, inst), merged))

    out += ["", "Unique lines by area (what each phase alone adds)"]
    header = (
        "%-*s" % (width, "Area")
        + "".join("%*s" % (col, n) for n in names)
        + "%*s" % (col, "merged")
    )
    out += [header, "-" * len(header)]
    for r in rows:
        if r == "Total":
            out.append("-" * len(header))
        cells = "".join("%*d" % (col, u.get(r, 0)) for u in c["unique"])
        out.append("%-*s" % (width, r) + cells + "%*d" % (col, c["merged"].get(r, 0)))

    with open(str(csv_path), "w") as f:
        f.write("phase,area,instrumented_lines,covered_alone,unique,merged_covered\n")
        for i, name in enumerate(names):
            for r in rows:
                f.write(
                    "%s,%s,%d,%d,%d,%d\n"
                    % (
                        name,
                        r,
                        c["instrumented"].get(r, 0),
                        c["alone"][i].get(r, 0),
                        c["unique"][i].get(r, 0),
                        c["merged"].get(r, 0),
                    )
                )
    return out


def source_page(source_path):
    """Link, relative to the dashboard, to llvm-cov's line-by-line page for a source file.
    llvm-cov show writes it to html/coverage/<absolute source path>.html."""
    return "html/coverage" + urllib.parse.quote(Path(source_path).as_posix()) + ".html"


def phase_status(name, meta, missing):
    """Merged result of a phase: FAILED if any run failed; INCOMPLETE if codecs are
    still missing after merging; otherwise PASSED ("" when no run recorded it)."""
    results = meta.get("phase_" + name, [])
    if not results:
        return ""
    if "FAILED" in results:
        return "FAILED"
    if name in missing:
        return "INCOMPLETE"
    return "PASSED"


def write_dashboard(path, src_dir, summary, contrib, meta, no_data=()):
    """Fill the dashboard template with this report's data."""

    def metrics(s):
        return dict(
            (m, {"covered": s[m]["covered"], "count": s[m]["count"]})
            for m in METRICS + ["regions"]
        )

    def first(key):
        return meta.get(key, [""])[0]

    areas = area_summary(summary, src_dir)
    names = contrib["names"] if contrib else []
    # Per phase: codecs missing in every run of that phase. A run of the same phase
    # with the streams fills them in; a run of another phase does not.
    missing = {}
    for name in names:
        sets = [set(v.split(",")) - {""} for v in meta.get("missing_" + name, [])]
        if sets and set.intersection(*sets):
            missing[name] = sorted(set.intersection(*sets))
    phases = []
    for i, name in enumerate(names):
        status = phase_status(name, meta, missing)
        phases.append(
            {
                "name": name,
                "status": status,
                "covered": contrib["alone"][i]["Total"],
                "unique": contrib["unique"][i]["Total"],
            }
        )
    data = {
        "meta": {
            "git_head": first("git_head"),
            "git_dirty": first("git_dirty"),
            "date": first("date"),
            "rocm_path": first("rocm_path"),
            "runs": max(1, len(meta.get("merged_run", []))),
            "conformance_dir": first("conformance_dir"),
            "conformance_missing": missing,
        },
        "totals": metrics(summary["data"][0]["totals"]),
        "areas": [
            dict(
                [
                    (m, {"covered": areas[a][m][0], "count": areas[a][m][1]})
                    for m in METRICS
                ],
                name=a,
                files=areas[a]["files"],
            )
            for a in AREA_ORDER
            if a in areas
        ],
        "files": [
            dict(
                metrics(s),
                path=rel.replace(os.sep, "/"),
                href=source_page(src_dir / rel),
            )
            for rel, s in source_files(summary, src_dir)
        ],
        "phases": phases,
        "phases_no_data": [
            {"name": n, "status": phase_status(n, meta, missing)} for n in no_data
        ],
        "contribution": None,
    }
    if contrib:
        rows = [a for a in AREA_ORDER if a in contrib["instrumented"]] + ["Total"]
        data["contribution"] = {
            "instrumented": contrib["instrumented"]["Total"],
            "merged": contrib["merged"]["Total"],
            "shared": contrib["shared"]["Total"],
            "areas": [
                {
                    "name": r,
                    "instrumented": contrib["instrumented"].get(r, 0),
                    "merged": contrib["merged"].get(r, 0),
                    "shared": contrib["shared"].get(r, 0),
                    "unique": [u.get(r, 0) for u in contrib["unique"]],
                }
                for r in rows
            ],
        }
    with open(str(SCRIPT_DIR / "coverage_dashboard.html")) as f:
        template = f.read()
    # "</" inside the JSON would end the <script> element early.
    payload = json.dumps(data).replace("</", "<\\/")
    with open(str(path), "w") as f:
        f.write(template.replace("__COVERAGE_DATA__", payload))


# --- main --------------------------------------------------------------------


def mem_type_list(value):
    try:
        types = [int(v) for v in value.split(",")]
    except ValueError:
        types = []
    if (
        not types
        or any(t not in (0, 1, 2) for t in types)
        or len(set(types)) != len(types)
    ):
        raise argparse.ArgumentTypeError(
            "expected a comma-separated list of distinct 0, 1, 2 such as 1 or 0,1"
        )
    return types


def main():
    parser = argparse.ArgumentParser(
        description="LLVM source-based code coverage for librocdecode (Linux only).",
        epilog="Environment: ROCM_PATH, ROCDECODE_COVERAGE_DIR (default $HOME/rocDecode_coverage), "
        "ROCDECODE_CONFORMANCE_DIR (as for validate.sh).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify ROCM_PATH, the LLVM coverage tools and the profile runtime, then exit",
    )
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser(
        "build",
        help="instrumented Debug build of librocdecode, installed into ROCM_PATH",
    )
    p.add_argument(
        "--build-dir",
        default=str(DEFAULT_BUILD_DIR),
        help="instrumented build dir (default: %(default)s)",
    )

    p = sub.add_parser(
        "run", help="run test phases against the instrumented library and report"
    )
    p.add_argument(
        "--build-dir",
        default=str(DEFAULT_BUILD_DIR),
        help="instrumented build dir (default: %(default)s)",
    )
    p.add_argument("--skip-ctest", action="store_true", help="skip the CTest phase")
    p.add_argument(
        "--skip-conformance", action="store_true", help="skip the conformance phases"
    )
    p.add_argument(
        "--mem-type",
        type=mem_type_list,
        help="output memory types for conformance, one phase each, e.g. 0,1",
    )

    p = sub.add_parser(
        "restore",
        help="reinstall the regular library from the regular build dir and verify it",
    )
    p.add_argument(
        "--build-dir",
        default=str(REGULAR_BUILD_DIR),
        help="regular build dir (default: %(default)s)",
    )

    p = sub.add_parser(
        "report", help="merge run directories into one accumulated report"
    )
    p.add_argument("runs", nargs="+", metavar="RUN_DIR")
    p.add_argument("--out", help="output dir (default: a new merged_<timestamp> dir)")

    args = parser.parse_args()
    try:
        if args.check:
            check_tools()
            report_conformance()
        elif args.command == "build":
            cmd_build(args)
        elif args.command == "run":
            cmd_run(args)
        elif args.command == "restore":
            cmd_restore(args)
        elif args.command == "report":
            cmd_report(args)
        else:
            parser.print_help()
            return 1
    except CoverageError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
