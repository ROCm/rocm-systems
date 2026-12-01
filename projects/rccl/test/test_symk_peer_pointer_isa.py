#!/usr/bin/env python3
"""Kernel ISA guards for the symmetric kernels' peer-pointer lookups.

SymkPeerPointerIsaTest compiles a probe shaped like allgather_LL_body and the
real AllGather_LL and AllReduce_AGxLL_R kernels for gfx942, gfx950 and gfx1250:
the probe's LL peer loop must issue no vector loads and no waits that hold back
the LL stores, and the real kernels' LL store loops no per-peer loads.
SymkTdmDeepLoopIsaTest compiles the real ReduceScatter_TmaLD and _LD kernels
for gfx1250: the TDM deep loop of reduceDeep() must keep its LDS reads in
flight together.

Device code only (-S): no GPU, no librccl.so. Needs a HIP compiler and a configured,
hipified tree; CI runs it in the `guards` phase of test/host/run_host_tests.sh. The TDM
guard skips there until CI has a ROCm with hip/amd_detail/amd_gfx1250_TDM.h.

Environment (all optional):
  RCCL_BUILD_DIR              configured build dir with hipify/ (default: <rccl>/build)
  HIPCXX, ROCM_PATH           HIP compiler (default: $ROCM_PATH/bin/amdclang++)
  RCCL_ISA_TEST_ALLOW_SKIP=1  skip instead of fail without a compiler or tree
  RCCL_ISA_TDM_ROCM_PATH      TDM-capable ROCm for the TDM guard
  RCCL_ISA_TDM_REQUIRED=1     fail instead of skip without a TDM toolchain
  RCCL_ISA_TEST_KEEP_DIR      keep the probe sources and .s files here
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

# The asm analyzers and their tests live in the kernel ISA counts library.
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "isa_counts")
)
from asm_metrics import MIN_LOOP_STORES, SERIAL_GROUP  # noqa: E402
from asm_metrics import analyze, analyze_tdm_deep_loop  # noqa: E402

RCCL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.environ.get("RCCL_BUILD_DIR") or os.path.join(RCCL_ROOT, "build")
HIPIFY_SRC = os.path.join(BUILD_DIR, "hipify", "src")
HIPIFY_INCLUDE = os.path.join(HIPIFY_SRC, "include")
HIPIFY_GENSRC = os.path.join(BUILD_DIR, "hipify", "gensrc")  # device_table.h
BUILD_INCLUDE = os.path.join(BUILD_DIR, "include")  # configured nccl.h
KEEP_DIR = os.environ.get("RCCL_ISA_TEST_KEEP_DIR")
ALLOW_SKIP = os.environ.get("RCCL_ISA_TEST_ALLOW_SKIP") == "1"
TDM_ROCM_PATH = os.environ.get("RCCL_ISA_TDM_ROCM_PATH")
# A ROCm named for TDM that lacks it is a setup error, not a skip.
TDM_REQUIRED = bool(TDM_ROCM_PATH) or os.environ.get("RCCL_ISA_TDM_REQUIRED") == "1"

# gfx9 retires loads and stores through one counter (vmcnt), in issue order, so
# a wait for a per-peer load also drains the LL store issued before it. gfx1250
# has separate load and store counters, and both are checked.
ARCHES = ("gfx942", "gfx950", "gfx1250")

# The flags dl_add_fat_object compiles the symmetric kernels with, one per line, written
# by the RCCL configure (cmake/DeviceLinker.cmake). Optimization is Release's in any
# build type; rccl's options and defines are the configure's.
FLAGS_FILE = os.path.join(BUILD_DIR, "device_build", "fat_object_flags.txt")

PROBE_KERNEL = "SymkPeerPointerProbe"

# Same shape as allgather_LL_body (src/device/symmetric/all_gather.cuh): the
# communicator sits in the kernarg segment, like ncclSymkDevWorkArgs, and each
# iteration broadcasts one LL packet to every LSA peer. The real kernels' loops
# also load user data, so only a probe that isolates the peer-pointer lookup
# can hold an exact limit of 0; the real kernels below get a per-loop limit.
# Not covered: bcast() inlined into a callee that takes the comm by reference
# (gfx1250 fp8), which reloads it after each store.
REAL_LL_KERNELS = ("SymkReal_AllGather_LL", "SymkReal_AllReduce_AGxLL_R")
PROBE_SRC = """\
#include "nccl_device.h"
#include "sym_kernels.h"
#include "symmetric/kernel.h"
#include "symmetric/all_gather.h"
#include "symmetric/all_reduce.h"

#define SYMK_ARGS ncclSymkDevWorkArgs4K NCCL_GRID_CONSTANT const args4K
extern "C" __global__ void SymkReal_AllGather_LL(SYMK_ARGS) {
  ncclSymkRun_AllGather_LL<false>(&args4K.args);
}
extern "C" __global__ void SymkReal_AllReduce_AGxLL_R(SYMK_ARGS) {
  ncclSymkRun_AllReduce_AGxLL_R<false, FuncSum, float>(&args4K.args);
}

struct ProbeArgs {
  ncclDevComm comm;
  ncclLLA2AHandle handle;
  uint64_t const* input;
  int n_iters;
};

extern "C" __global__ void SymkPeerPointerProbe(ProbeArgs const args) {
  ncclLLA2ASession<ncclCoopCta> lla2a(ncclCoopCta(), args.comm, ncclTeamLsa(args.comm), args.handle, blockIdx.x,
                                      /*maxElts=*/512, /*multimem=*/false, args.comm.lsaMultimem);
  uint64_t x = args.input[threadIdx.x];
  for (int i = 0; i < args.n_iters; i++) {
    lla2a.bcast(i * blockDim.x + threadIdx.x, x + i);
  }
}
"""


def _find_hipcxx(rocm=None):
    """A clang driver for -x hip, from `rocm` only if given. Not CXX: it is often g++."""
    val = os.environ.get("HIPCXX")
    if val and not rocm:
        return shutil.which(val)
    root = rocm or os.environ.get("ROCM_PATH", "/opt/rocm")
    for cand in (
        os.path.join(root, "bin", "amdclang++"),
        os.path.join(root, "llvm", "bin", "clang++"),
    ):
        if os.access(cand, os.X_OK):
            return cand
    return None if rocm else shutil.which("amdclang++")


HIPCXX = _find_hipcxx()
# The symmetric headers and device_table.h are for the real kernels.
HAVE_TREE = all(
    os.path.isfile(p)
    for p in (
        os.path.join(HIPIFY_INCLUDE, "nccl_device.h"),
        os.path.join(HIPIFY_SRC, "device", "symmetric", "reduce_scatter.h"),
        os.path.join(HIPIFY_GENSRC, "device_table.h"),
        os.path.join(BUILD_INCLUDE, "nccl.h"),
        FLAGS_FILE,
    )
)


def _compile(workdir, name, src_text, arch, hipcxx_cmd=None):
    """Compile `src_text` to asm for `arch`: (returncode, asm, command + output)."""
    src = os.path.join(workdir, f"{name}.cpp")
    with open(src, "w") as f:
        f.write(src_text)
    out = os.path.join(workdir, f"{name}.{arch}.s")
    # hipify/src/include first: build/include/nccl_device/ is a copy that only
    # copy_nccl_device_headers refreshes.
    sub = ("include/nccl_device", "include/plugin", "", "device")
    includes = [HIPIFY_INCLUDE, *(os.path.join(HIPIFY_SRC, d) for d in sub)]
    includes += [HIPIFY_GENSRC, BUILD_INCLUDE]
    with open(FLAGS_FILE) as f:
        flags = [ln for ln in f.read().splitlines() if ln]
    flags += [f"-I{d}" for d in includes]
    cmd = [*(hipcxx_cmd or [HIPCXX, "-x", "hip"]), f"--offload-arch={arch}"]
    cmd += ["--offload-device-only", "-S", *flags, "-o", out, src]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    asm = ""
    if proc.returncode == 0:
        with open(out) as f:
            asm = f.read()
    return proc.returncode, asm, " ".join(cmd) + "\n" + proc.stdout + proc.stderr


def _summary(r):
    return (
        f"loops={r['loops']} loop_stores={r['loop_stores']} "
        f"loop_loads={len(r['loop_loads'])} stall_waits={len(r['stall_waits'])} "
        f"calls={len(r['calls'])}"
    )


def _sample(lines, limit=6):
    more = "\n    ..." if len(lines) > limit else ""
    return "\n    ".join(lines[:limit]) + more


class ToolchainTest(unittest.TestCase):
    """Makes a run without a compiler or tree red: a fully skipped suite exits 0."""

    @unittest.skipIf(ALLOW_SKIP, "RCCL_ISA_TEST_ALLOW_SKIP=1")
    def test_hip_compiler_available(self):
        self.assertIsNotNone(
            HIPCXX,
            "no HIP compiler found: set ROCM_PATH or HIPCXX, or set "
            "RCCL_ISA_TEST_ALLOW_SKIP=1 to skip on a box without ROCm",
        )

    @unittest.skipIf(ALLOW_SKIP, "RCCL_ISA_TEST_ALLOW_SKIP=1")
    def test_hipified_tree_available(self):
        self.assertTrue(
            HAVE_TREE,
            f"no configured, hipified tree under {BUILD_DIR}: configure RCCL and "
            "build hipify_all, or point RCCL_BUILD_DIR at a build that has one",
        )

    @unittest.skipUnless(HAVE_TREE, "no hipified tree")
    def test_tdm_compiler_is_not_hipcxx(self):
        """A bad RCCL_ISA_TDM_ROCM_PATH fails the TDM suite even with no HIPCXX."""
        env = dict(os.environ, HIPCXX="/no", RCCL_ISA_TDM_ROCM_PATH="/no")
        cmd = [sys.executable, __file__, "SymkTdmDeepLoopIsaTest"]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True).stderr
        self.assertRegex(out, r"(?s)no HIP compiler under /no\).*\nFAILED")


@unittest.skipUnless(HIPCXX and HAVE_TREE, "no HIP compiler or hipified tree")
class SymkPeerPointerIsaTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.results = {}
        cls.errors = {}
        with tempfile.TemporaryDirectory() as tmp:
            workdir = KEEP_DIR or tmp
            os.makedirs(workdir, exist_ok=True)
            for arch in ARCHES:
                rc, asm, log = _compile(
                    workdir, "symk_peer_pointer_probe", PROBE_SRC, arch
                )
                if rc != 0:
                    cls.errors[arch] = log
                    continue
                for sym in (PROBE_KERNEL, *REAL_LL_KERNELS):
                    r = cls.results[arch, sym] = analyze(asm, sym)
                    print(f"{arch} {sym}: {_summary(r) if r else 'absent'}")

    def _result(self, arch, sym=PROBE_KERNEL):
        if arch in self.errors:
            self.fail(f"probe failed to compile for {arch}:\n{self.errors[arch]}")
        r = self.results[arch, sym]
        if r is None:
            self.fail(f"{sym} not found in the {arch} asm")
        return r

    def test_probe_is_not_vacuous(self):
        """The limits below are 0: a probe that lost its loop passes them free."""
        for arch in ARCHES:
            with self.subTest(arch=arch):
                r = self._result(arch)
                if r["loops"] < 1 or r["loop_stores"] < MIN_LOOP_STORES:
                    self.fail(
                        f"{arch}: expected a loop with >= {MIN_LOOP_STORES} "
                        f"LL stores in the probe; {_summary(r)}"
                    )
                if r["calls"]:
                    self.fail(
                        f"{arch}: probe is not fully inlined:\n    "
                        + _sample(r["calls"])
                    )

    def test_no_vector_loads_in_peer_loop(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                loads = self._result(arch)["loop_loads"]
                if loads:
                    self.fail(
                        f"{arch}: {len(loads)} vector loads inside the LL peer "
                        f"loop:\n    {_sample(loads)}\nA bcast() helper reads memory "
                        "per peer. Keep the lookup in kernarg/scalar data (lsaFlatBase "
                        "+ peer * stride4G for LSA peers), see core__funcs.h."
                    )

    def test_no_store_stalling_waits_in_peer_loop(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                waits = self._result(arch)["stall_waits"]
                if waits:
                    self.fail(
                        f"{arch}: {len(waits)} waits inside the LL peer loop "
                        f"hold back the LL stores:\n    {_sample(waits)}\n"
                        "Each one serializes a peer store behind a memory read."
                    )

    def test_real_ll_store_loops_load_no_peer_pointers(self):
        """User data costs an LL store loop up to 3 loads, a lookup 2 per peer."""
        for arch in ARCHES:
            for sym in REAL_LL_KERNELS:
                with self.subTest(arch=arch, kernel=sym):
                    loops = self._result(arch, sym)["per_loop"].items()
                    ll = [(k, s, n) for k, (s, n) in loops if s >= MIN_LOOP_STORES]
                    bad = [f"{k}: {s} stores, {n} loads" for k, s, n in ll if n >= 8]
                    if not ll or bad:
                        self.fail(
                            f"{arch} {sym}: of {len(ll)} loops with >= 8 LL stores, "
                            "these load 8 or more times (once per unrolled peer):"
                            f"\n    {_sample(bad)}\nThe peer-pointer lookup reads "
                            "memory per peer, see test_no_vector_loads_in_peer_loop."
                        )


# reduceDeep() with EnableTma stages each peer tile into LDS with
# tensor_load_to_lds, then every lane reads it back with ds_load. The reads
# overlap only if the whole inlined kernel leaves registers to keep several in
# flight, so this compiles the real kernels rather than a probe.
TDM_ARCH = "gfx1250"
# (red, type) pairs checked; names and template arguments as symmetric/generate.py.
# bf16 and fp8 already read one LDS value at a time, so they are not checked.
TDM_CHECKED = (("sum", "f32"), ("avg", "f32"), ("sum", "f16"), ("avg", "f16"))
TDM_RED_FUNC = {"sum": "FuncSum", "avg": "FuncSumPostDiv"}
TDM_TYPE_CXX = {"f32": "float", "f16": "half"}
# A few such reads (a tail, say) are not the regression: the cached getter
# serialized 16 or more per kernel, the code before it at most 4.
MAX_SERIALIZED_READS = 4

# The TDM_SUPPORTED test of src/device/tdm/tdmCopy.h, in a gfx1250 device pass.
TDM_TOOLCHAIN_PROBE_SRC = """\
#if !__has_include(<hip/amd_detail/amd_gfx1250_TDM.h>)
#error "no hip/amd_detail/amd_gfx1250_TDM.h"
#endif
#if !__has_builtin(__builtin_amdgcn_tensor_load_to_lds)
#error "no __builtin_amdgcn_tensor_load_to_lds"
#endif
"""


def tdm_probe_symbol(algo, red, ty):
    return f"SymkTdmProbe_{algo}_{red}_{ty}"


def _tdm_probe_source():
    hdrs = ("sym_kernels.h", "symmetric/kernel.h", "symmetric/reduce_scatter.h")
    lines = [f'#include "{h}"' for h in hdrs]
    for algo in ("TmaLD", "LD"):
        for red, ty in TDM_CHECKED:
            lines += [
                f'extern "C" __global__ void {tdm_probe_symbol(algo, red, ty)}('
                "ncclSymkDevWorkArgs4K NCCL_GRID_CONSTANT const args4K) {",
                f"  ncclSymkRun_ReduceScatter_{algo}<false, {TDM_RED_FUNC[red]}, "
                f"{TDM_TYPE_CXX[ty]}>(&args4K.args);",
                "}",
            ]
    return "\n".join(lines) + "\n"


# RCCL_ISA_TDM_ROCM_PATH's compiler, or the one the LL guard uses.
TDM_ROCM = TDM_ROCM_PATH or os.environ.get("ROCM_PATH", "/opt/rocm")
TDM_HIPCXX = _find_hipcxx(TDM_ROCM_PATH) if TDM_ROCM_PATH else HIPCXX


def _tdm_hip_cmd():
    cmd = [TDM_HIPCXX, "-x", "hip"]
    if os.path.isdir(os.path.join(TDM_ROCM, "include", "hip")):
        cmd.append(f"--rocm-path={TDM_ROCM}")
    return cmd


def _tdm_toolchain_missing(workdir):
    """None if the compiler can build the gfx1250 TDM path, else the reason."""
    if not TDM_HIPCXX:
        return f"no HIP compiler under {TDM_ROCM}"
    src = os.path.join(workdir, "tdm_toolchain_probe.cpp")
    with open(src, "w") as f:
        f.write(TDM_TOOLCHAIN_PROBE_SRC)
    cmd = _tdm_hip_cmd() + [f"--offload-arch={TDM_ARCH}", "--offload-device-only"]
    cmd += ["-fsyntax-only", src]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0:
        return None
    out = (proc.stdout + proc.stderr).splitlines()
    errors = [ln.split("error: ", 1)[1] for ln in out if "error: " in ln]
    return f"{TDM_HIPCXX}: " + ("; ".join(errors[:2]) or "TDM probe failed")


def _tdm_summary(r):
    keys = "lds_reads serialized dscnt_waits drain_waits tdm_loads loop_scratch"
    text = " ".join(f"{k}={r.get(k)}" for k in keys.split() + ["vgpr", "occupancy"])
    return f"{text} scratch={r.get('scratch')} in_flight={r['in_flight']:.2f}"


# setUpClass probes TDM_HIPCXX, the RCCL_ISA_TDM_ROCM_PATH compiler, so HIPCXX does not gate this.
@unittest.skipUnless(HAVE_TREE, "no hipified tree")
class SymkTdmDeepLoopIsaTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.error = None
        cls.results = {}
        with tempfile.TemporaryDirectory() as tmp:
            workdir = KEEP_DIR or tmp
            os.makedirs(workdir, exist_ok=True)
            cls.no_tdm = _tdm_toolchain_missing(workdir)
            if cls.no_tdm:
                verdict = "FAIL" if TDM_REQUIRED else "SKIP, not enforced"
                print(f"{TDM_ARCH}: no TDM toolchain ({verdict}): {cls.no_tdm}")
                return
            src = _tdm_probe_source()
            rc, asm, log = _compile(
                workdir, "symk_tdm_probe", src, TDM_ARCH, _tdm_hip_cmd()
            )
            if rc != 0:
                cls.error = log
                return
            for algo in ("TmaLD", "LD"):
                for red, ty in TDM_CHECKED:
                    sym = tdm_probe_symbol(algo, red, ty)
                    r = cls.results[sym] = analyze_tdm_deep_loop(asm, sym)
                    if algo == "TmaLD":
                        print(f"{TDM_ARCH} {sym}: {_tdm_summary(r) if r else 'absent'}")

    def setUp(self):
        if not self.no_tdm:
            return
        msg = (
            f"no TDM toolchain for {TDM_ARCH} ({self.no_tdm}), so TmaLD compiles to "
            "LD: set RCCL_ISA_TDM_ROCM_PATH to a ROCm with amd_gfx1250_TDM.h"
        )
        if TDM_REQUIRED:
            self.fail(msg)
        self.skipTest(msg)

    def _result(self, algo, red, ty):
        if self.error:
            self.fail(f"TDM probe failed to compile for {TDM_ARCH}:\n{self.error}")
        sym = tdm_probe_symbol(algo, red, ty)
        r = self.results.get(sym)
        if r is None:
            self.fail(f"{sym} not found in the {TDM_ARCH} asm")
        return r

    def test_tdm_path_is_compiled(self):
        """Without TDM in TmaLD the overlap check below proves nothing."""
        for red, ty in TDM_CHECKED:
            with self.subTest(red=red, ty=ty):
                tma = self._result("TmaLD", red, ty)
                if not (tma["region_loops"] and tma["tdm_loads"] and tma["lds_reads"]):
                    self.fail(
                        f"ReduceScatter_TmaLD {red} {ty}: no deep loop with "
                        f"tensor_load_to_lds and LDS reads; {_tdm_summary(tma)}\n"
                        "The toolchain supports TDM, so the TDM path was compiled "
                        "out (NCCL_SYMK_TILE_TDM, TDM_SUPPORTED)."
                    )
                if self._result("LD", red, ty)["tdm_loads_all"]:
                    self.fail(f"ReduceScatter_LD {red} {ty} uses TDM: probe is wrong")

    def test_deep_loop_lds_reads_overlap(self):
        for red, ty in TDM_CHECKED:
            with self.subTest(red=red, ty=ty):
                r = self._result("TmaLD", red, ty)
                if r["serialized"] > MAX_SERIALIZED_READS:
                    self.fail(
                        f"ReduceScatter_TmaLD {red} {ty}: {r['serialized']} LDS "
                        "reads in the deep loop are issued and waited for in groups "
                        f"of {SERIAL_GROUP} or fewer (limit {MAX_SERIALIZED_READS}); "
                        f"{_tdm_summary(r)}\nreduceDeep() holds registers the "
                        "reads need, e.g. a value cached across the loop. On the "
                        "EnableTma path, recompute it per use instead."
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
