# *************************************************************************
#  * Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
#  *
#  * See LICENSE.txt for license information
#  ************************************************************************
"""Functional tests for librccl_device.bc, driven through the GoogleTest
binaries built from bindings/ir/test/IR_test.cpp (single process) and
bindings/ir/test/IR_gin_mpi_test.cpp (multi-rank, under mpirun).

Each pytest case runs a binary restricted to a single --gtest_filter so
failures map cleanly to the underlying device API. Outcomes are mapped by
`summarize_gtest` (conftest.py) so the pytest result mirrors what GoogleTest actually did:

  * any failure / non-zero exit            -> pytest FAILED
  * at least one real pass                 -> pytest PASSED
  * clean run where every case SKIPPED     -> pytest SKIPPED (with the reason)

That last rule matters for the GIN/composite cases: when the host lacks the
hardware/runtime to actually exercise a barrier (e.g. <2 GPUs, or no cuMem /
symmetric-memory support), GoogleTest SKIPs and exits 0 — without this mapping
those would misleadingly show as PASSED.
"""

import importlib.util
import os
import re
import subprocess

import pytest

_C_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)

# ncclGinType_t values; bit N of ncclGin_BackendMaskAll() is backend N.
_GIN_PROXY, _GIN_ANVIL_SDMA = 2, 7


def _disassemble(paths, bitcode):
    """Textual IR of `bitcode`, from llvm-dis."""
    return subprocess.run([os.path.join(paths.LLVM_BIN, "llvm-dis"), bitcode, "-o", "-"],
                          stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout


def _exported(ir):
    """Names of the definitions in textual IR that are neither internal nor private."""
    return set(re.findall(r"^define (?!internal |private )[^@\n]*@(\w+)\(", ir, re.M))


def _makefile_public_api(ir_dir):
    """RCCL_DEVICE_BC_PUBLIC_API as bindings/ir/Makefile expands it."""
    proc = subprocess.run(
        ["make", "-s", "-C", ir_dir, "-f", "Makefile", "NCCL_EMIT_LLVM_IR=1",
         "--eval", "__print_api: ; @echo $(RCCL_DEVICE_BC_PUBLIC_API)", "__print_api"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert proc.returncode == 0 and proc.stdout.strip(), (
        f"could not evaluate RCCL_DEVICE_BC_PUBLIC_API in bindings/ir/Makefile: {proc.stderr[-2000:]}")
    return set(proc.stdout.strip().split(","))


@pytest.mark.ir_device
@pytest.mark.peer_pointer
def test_get_peer_pointer_team(run_gtest, summarize_gtest):
    """[A] ncclGetPeerPointerTeam — 20 pointer-arithmetic cases."""
    proc, log = run_gtest("IRDeviceTest.A_GetPeerPointerTeam",
                          "ir_peer_pointer.log")
    summarize_gtest(proc, log, "ncclGetPeerPointerTeam")


@pytest.mark.ir_device
@pytest.mark.lsa_barrier
@pytest.mark.gin_barrier
@pytest.mark.composite_barrier
def test_session_size_getters(run_gtest, summarize_gtest):
    """[A2] ncclLsaBarrierSession_C_size/_C_alignof and their GIN/composite
    peers return the session struct sizes and alignments the consumer compiles
    against."""
    proc, log = run_gtest("IRDeviceTest.A2_SessionSizeGetters", "ir_session_size.log")
    summarize_gtest(proc, log, "session size getters")


@pytest.mark.ir_device
@pytest.mark.peer_pointer
def test_resource_buffer_peer_pointer_shim(run_gtest, summarize_gtest):
    """[A3] ncclGetResourceBufferPeerPointer_X passes the flattened team to the
    peer-pointer math in {nRanks, rank, stride} order."""
    proc, log = run_gtest("IRDeviceTest.A3_ResourceBufferPeerPointerShim",
                          "ir_resbuf_peer_pointer.log")
    summarize_gtest(proc, log, "ncclGetResourceBufferPeerPointer_X")


@pytest.mark.ir_device
@pytest.mark.coop
def test_coop_init_and_accessors(run_gtest, summarize_gtest):
    """[B1-B5] ncclCoopAnyInit* + ncclCoopSize/ThreadRank/NumThreads."""
    proc, log = run_gtest(
        "IRDeviceTest.B1_*:IRDeviceTest.B2_*:IRDeviceTest.B3*:"
        "IRDeviceTest.B4*:IRDeviceTest.B5_*",
        "ir_coop_init.log",
    )
    summarize_gtest(proc, log, "ncclCoopAny init/accessors")


@pytest.mark.ir_device
@pytest.mark.coop
def test_coop_sync(run_gtest, summarize_gtest):
    """[B6] ncclCoopSync — all five coop types complete."""
    proc, log = run_gtest("IRDeviceTest.B6_CoopSync", "ir_coop_sync.log")
    summarize_gtest(proc, log, "ncclCoopSync")


@pytest.mark.ir_device
@pytest.mark.lsa_barrier
def test_lsa_barrier_session(run_gtest, summarize_gtest):
    """[B7] ncclLsaBarrierSession structural check, Init/Sync/Destroy on a
    one-rank stand-in communicator, the InitH_P team order (+ multi-rank
    runtime cases skipped)."""
    proc, log = run_gtest("IRDeviceTest.B7*", "ir_lsa_barrier.log")
    summarize_gtest(proc, log, "ncclLsaBarrierSession")


@pytest.mark.ir_device
@pytest.mark.gin_barrier
@pytest.mark.composite_barrier
def test_bucket_c_symbols_linkable(run_gtest, summarize_gtest):
    """[C0] All seven bucket-C thunks resolve/export from librccl_device.bc.

    Takes the device address of ncclGinBarrierSession{Init,InitAllContexts,
    Sync,Destroy} and ncclBarrierSession{Init,Sync,Destroy}; a
    missing/renamed/internalized export fails the device link or yields a
    null address. No live resources needed.
    """
    proc, log = run_gtest("IRDeviceTest.C0_BucketCSymbolsLinkable",
                          "ir_bucket_c_symbols.log")
    summarize_gtest(proc, log, "bucket C symbol link coverage")


@pytest.mark.ir_device
@pytest.mark.gin_barrier
def test_gin_barrier_session(run_gtest, summarize_gtest):
    """[C1] ncclGinBarrierSession structural check, the Init_P team and handle
    order (+ runtime case skipped)."""
    proc, log = run_gtest("IRDeviceTest.C1*", "ir_gin_barrier.log")
    summarize_gtest(proc, log, "ncclGinBarrierSession")


@pytest.mark.ir_device
@pytest.mark.composite_barrier
def test_composite_barrier_session(run_gtest, summarize_gtest):
    """[C2] composite ncclBarrierSession structural check, the Init_P inner and
    outer team order (+ runtime skipped)."""
    proc, log = run_gtest("IRDeviceTest.C2*", "ir_composite_barrier.log")
    summarize_gtest(proc, log, "ncclBarrierSession")


@pytest.mark.ir_device
@pytest.mark.lsa_barrier
@pytest.mark.gin_barrier
@pytest.mark.composite_barrier
def test_barrier_session_exports(ir_bitcode, paths):
    """[B7/C] librccl_device.bc exports every barrier-session thunk the wrapper declares.

    A thunk reaches consumers only through NCCL_IR_EXPORT: without it the
    bitcode build internalizes the definition, and the consumer-side
    declaration has C++ linkage. The names, session size and alignment getters included,
    are read from nccl_device_wrapper.h, so an entry point a sync adds is
    covered too, and every one nccl_device_wrapper__impl.h defines must be
    declared there. They are checked against the non-internal definitions
    llvm-dis finds in the Makefile-built bitcode and against the public-API
    lists in bindings/ir/CMakeLists.txt (-DNCCL_EMIT_LLVM_IR=ON) and
    bindings/ir/Makefile.
    """
    ir_dir = os.path.join(paths.RCCL_DIR, "bindings", "ir")
    session_api = re.compile(r"\b(nccl\w*BarrierSession(?:Init|Arrive|Wait|Sync|Destroy|_C_size|_C_alignof)\w*)\s*\(")

    def session_names(source):
        with open(os.path.join(ir_dir, source)) as fh:
            return set(session_api.findall(_C_COMMENT.sub("", fh.read())))

    declared = session_names("nccl_device_wrapper.h")
    assert {"ncclLsaBarrierSessionInit", "ncclBarrierSessionSync", "ncclLsaBarrierSession_C_size"} <= declared, (
        f"could not read the barrier-session declarations: {sorted(declared)}")
    # A definition without a declaration is never exported, and the checks below start from the declarations.
    undeclared = session_names("nccl_device_wrapper__impl.h") - declared
    assert not undeclared, (
        f"defined in nccl_device_wrapper__impl.h but not declared in nccl_device_wrapper.h: {sorted(undeclared)}")

    exported = _exported(_disassemble(paths, ir_bitcode))

    with open(os.path.join(ir_dir, "CMakeLists.txt")) as fh:
        # Strip comments first: a comment may contain parentheses.
        cmake_text = re.sub(r"#[^\n]*", "", fh.read())
    public_api = re.search(r"^set\(RCCL_DEVICE_BC_PUBLIC_API\b(.*?)\)", cmake_text, re.M | re.S)
    assert public_api, "could not read set(RCCL_DEVICE_BC_PUBLIC_API ...) in bindings/ir/CMakeLists.txt"
    listed = set(public_api.group(1).split())

    # NCCL_IR_EXPORT's `retain` keeps a thunk in the Makefile-built bitcode whether or not
    # its name is in RCCL_DEVICE_BC_PUBLIC_API, so the bitcode check cannot catch a name
    # missing from the Makefile's list. Read the list itself, as make expands it.
    make_listed = _makefile_public_api(ir_dir)

    problems = [f"{where}: missing {', '.join(sorted(declared - have))}"
                for where, have in ((f"exported from {ir_bitcode}", exported),
                                    ("bindings/ir/CMakeLists.txt public API", listed),
                                    ("bindings/ir/Makefile public API", make_listed))
                if declared - have]
    assert not problems, "barrier-session thunks: " + "; ".join(problems)


def _flydsl_bitcode_module(paths):
    """nccl4py's FlyDSL _bitcode.py, loaded by path, reading IR with this suite's llvm-dis."""
    path = os.path.join(paths.RCCL_DIR, "bindings", "nccl4py", "nccl", "core", "device", "flydsl", "_bitcode.py")
    spec = importlib.util.spec_from_file_location("_ir_device_flydsl_bitcode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._llvm_tool = lambda name: os.path.join(paths.LLVM_BIN, name)
    return mod


@pytest.mark.ir_device
def test_flydsl_loader_reads_the_built_bitcode(ir_bitcode, paths):
    """The FlyDSL loader's IR readers on the bitcode this suite builds.

    check_target passes when bitcode_target_chip finds no target-cpu, and
    check_gin_backend trusts bitcode_gin_backend_mask, so both must read the
    real llvm-dis output: the chip is the one the bitcode was built for, and
    the mask is exactly the proxy backend, plus Anvil SDMA when the RCCL build
    has it (ENABLE_ROCSHMEM_GIN=ON).
    """
    bitcode = _flydsl_bitcode_module(paths)
    arch = paths.ARCH.split(":")[0]
    assert bitcode.bitcode_target_chip(ir_bitcode) == arch
    assert bitcode.check_target(ir_bitcode, arch) == (arch, arch)

    # As the bindings/ir Makefile decides: RCCL_IR_GIN_ANVIL_SDMA, else the
    # build's NCCL_GIN_ANVIL_SDMA_AVAILABLE, else whether the sdma/ headers are staged.
    sdma = os.environ.get("RCCL_IR_GIN_ANVIL_SDMA")
    if sdma is None:
        config = os.path.join(paths.RCCL_BUILD, "hipify", "src", "include", "nccl_device", "gin",
                              "rccl_gin_config.h")
        if os.path.isfile(config):
            with open(config) as fh:
                m = re.search(r"^#define NCCL_GIN_ANVIL_SDMA_AVAILABLE ([01])\b", fh.read(), re.M)
            assert m, f"no NCCL_GIN_ANVIL_SDMA_AVAILABLE in {config}"
            sdma = m.group(1)
        else:
            sdma = "1" if os.path.isfile(os.path.join(
                paths.RCCL_BUILD, "include", "nccl_device", "gin", "anvil_sdma", "sdma",
                "anvil_device.hpp")) else "0"
    want = (1 << _GIN_PROXY) | ((1 << _GIN_ANVIL_SDMA) if sdma == "1" else 0)
    mask = bitcode.bitcode_gin_backend_mask(ir_bitcode)
    assert mask == want, (f"{ir_bitcode}: GIN backend mask {mask:#x}, want {want:#x} "
                          f"(PROXY{' and ANVIL_SDMA' if sdma == '1' else ' only'})")


@pytest.mark.ir_device
def test_flydsl_lowers_every_b128_call_in_the_built_bitcode(ir_bitcode, paths):
    """The FlyDSL loader's b128 lowering leaves no b128 intrinsic call in the built bitcode.

    The AMDGPU backend cannot select the syncscope-carrying b128 intrinsics the
    GIN proxy path emits, so _lower_b128 rewrites them before codegen and
    _verify_slim rejects any call it did not recognise. Run it on the real
    llvm-dis output, in every store mode, so an operand spelling it does not
    know fails here rather than when a FlyDSL kernel binds. Archs and compilers
    without the b128 builtins emit none, and the check passes trivially.
    """
    bitcode = _flydsl_bitcode_module(paths)
    ir = _disassemble(paths, ir_bitcode)
    calls = len(bitcode._B128_CALL_RE.findall(ir))
    for mode in bitcode.B128_STORE_MODES:
        left = bitcode._B128_CALL_RE.findall(bitcode._lower_b128(ir, mode))
        assert not left, (f"{ir_bitcode}: {len(left)} of {calls} b128 calls survive "
                          f"_lower_b128 ({mode!r}), e.g. {left[0].strip()}")


@pytest.mark.ir_device
@pytest.mark.reduce_copy
def test_reduce_copy_typed_exports(ir_bitcode, paths):
    """[D0] librccl_device.bc exports exactly the typed ReduceCopy thunks.

    The op and type matrix is read from where the thunks are defined (src/util.h
    type lists, expanded for HIP by the preprocessor, and the
    NCCL_IR_DEFINE_API_* lines of nccl_device_wrapper__impl.h). The bitcode
    checked here comes from the bindings/ir Makefile, so its public-API list
    is covered by what the bitcode exports; the -DEMIT_LLVM_IR=ON bitcode is
    covered by comparing the thunk list bindings/ir/CMakeLists.txt builds
    with the same matrix.
    """
    ir_dir = os.path.join(paths.RCCL_DIR, "bindings", "ir")
    types = subprocess.run(
        [os.path.join(paths.LLVM_BIN, "clang++"), "-E", "-P", "-x", "c++",
         "-D__HIP_PLATFORM_AMD__", "-I", ir_dir, "-"],
        input='#include "src/util.h"\n#define NCCL_IR_TYPE_NAME(name, type) name\n'
              "ALL NCCL_IR_TYPES(NCCL_IR_TYPE_NAME)\n"
              "MULTIMEM NCCL_IR_MULTIMEM_TYPES(NCCL_IR_TYPE_NAME)\n",
        stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout
    types = dict(line.split(None, 1) for line in types.splitlines() if line.strip())
    types = {k: v.split() for k, v in types.items()}
    with open(os.path.join(ir_dir, "nccl_device_wrapper__impl.h")) as fh:
        ops = re.findall(r"^NCCL_IR_DEFINE_API_(ALL|MULTIMEM)_TYPES\((\w+)\)", fh.read(), re.M)
    assert ops and types.get("ALL") and types.get("MULTIMEM"), (
        f"could not read the ReduceCopy op/type matrix: ops={ops} types={types}")
    expected = {f"{op}_{t}" for kind, op in ops for t in types[kind]}

    exported = _exported(_disassemble(paths, ir_bitcode))
    thunk = re.compile(r"(?:%s)_[A-Z][A-Z0-9]*$" % "|".join(op for _, op in ops))
    problems = []

    def compare(where, have, only_thunks):
        missing = sorted(expected - have)
        unexpected = sorted(s for s in have - expected if not only_thunks or thunk.match(s))
        if missing:
            problems.append(f"{where}: {len(missing)} of {len(expected)} missing "
                            f"({', '.join(missing[:6])})")
        if unexpected:
            problems.append(f"{where}: {len(unexpected)} not in the src/util.h / nccl_device_wrapper__impl.h matrix "
                            f"({', '.join(unexpected[:6])})")

    compare(f"exported from {ir_bitcode}", exported, only_thunks=True)

    # CMake builds its own public-API list (foreach(_op ...) x foreach(_ty
    # ${<types var>})); expand it the same way from the set() type lists.
    with open(os.path.join(ir_dir, "CMakeLists.txt")) as fh:
        cmake = fh.read()
    cmake_types = {name: vals.split() for name, vals in
                   re.findall(r"^\s*set\((RCCL_IR_\w+_TYPES)\s+([^)]*)\)", cmake, re.M)}
    loops = re.findall(r"foreach\(_op\s+([^)]*)\)\s*foreach\(_ty\s+\$\{(\w+)\}\)", cmake)
    assert loops and all(var in cmake_types for _, var in loops), (
        f"could not read the ReduceCopy thunk list from bindings/ir/CMakeLists.txt: "
        f"loops={loops} types={cmake_types}")
    compare("bindings/ir/CMakeLists.txt public API",
            {f"{op}_{t}" for op_list, var in loops
             for op in op_list.split() for t in cmake_types[var]},
            only_thunks=False)

    assert not problems, "typed ReduceCopy thunks: " + "; ".join(problems)


@pytest.mark.ir_device
@pytest.mark.reduce_copy
def test_reduce_copy_typed_local(run_gtest, summarize_gtest, paths, monkeypatch):
    """[D1] ncclLocalReduceSumCopy_{I8,F32,BF16}: 3 sources -> 2 destinations."""
    # D1 raises the stack limit (to 32 KiB). HSA_NO_SCRATCH_RECLAIM=1 makes
    # ROCr map that for every wave slot of the GPU, more than MI300X's scratch
    # aperture holds; with reclaim it maps what this dispatch needs.
    monkeypatch.setenv("HSA_NO_SCRATCH_RECLAIM", "0")
    # Too small a stack can fault, return wrong sums or hang, so every failure
    # names the stack limit the probe in IR_reduce_copy_test.cpp chose.
    log = os.path.join(paths.LOGDIR, "ir_reduce_copy.log")
    try:
        proc, log = run_gtest("IRReduceCopyTest.*", "ir_reduce_copy.log")
        timed_out = None
    except subprocess.TimeoutExpired as e:
        proc, timed_out = None, e
    try:
        with open(log, errors="replace") as fh:
            out = fh.read()
    except OSError:
        out = ""
    stack = re.search(r"\[IRReduceCopyTest\] (.*)", out)
    stack = stack.group(1) if stack else "stack probe did not report"
    if timed_out:
        raise AssertionError(f"typed ReduceCopy thunks hung ({timed_out}) [{stack}]")
    try:
        summarize_gtest(proc, log, "typed ReduceCopy thunks")
    except AssertionError as e:
        raise AssertionError(f"{e} [{stack}]") from None
    # an empty filter match would also exit 0
    for t in ("I8", "F32", "BF16"):
        assert f"[       OK ] IRReduceCopyTest.D1_LocalReduceSumCopy_{t}" in out, (
            f"D1 {t} did not run, see {log} [{stack}]")


@pytest.mark.ir_device
@pytest.mark.gin_barrier
@pytest.mark.mpi
def test_gin_barrier_session_functional_mpi(run_gin_mpi_gtest, summarize_gtest):
    """[C1 functional] ncclGinBarrierSession{Init,Sync} over a live 2-rank GIN
    rail barrier, under `mpirun -np 2`.

    Reports SKIPPED (not PASSED) when the host can't actually run it — e.g.
    fewer than 2 GPUs, or no cuMem/symmetric-memory support.
    """
    proc, log = run_gin_mpi_gtest(
        "IRGinBarrierMPITest.C1_GinBarrierSession_TwoRanks",
        "ir_gin_barrier_mpi.log",
    )
    summarize_gtest(proc, log, "GIN barrier functional (2-rank)")


@pytest.mark.ir_device
@pytest.mark.composite_barrier
@pytest.mark.mpi
def test_composite_barrier_session_functional_mpi(run_gin_mpi_gtest, summarize_gtest):
    """[C2 functional] composite ncclBarrierSession{Init,Sync} (inner LSA +
    outer GIN) over a live 2-rank comm. Same skip semantics as the GIN case.
    """
    proc, log = run_gin_mpi_gtest(
        "IRGinBarrierMPITest.C2_CompositeBarrierSession_TwoRanks",
        "ir_composite_barrier_mpi.log",
    )
    summarize_gtest(proc, log, "composite barrier functional (2-rank)")


@pytest.mark.ir_device
@pytest.mark.composite_barrier
@pytest.mark.mpi
def test_world_barrier_session_p_functional_mpi(run_gin_mpi_gtest, summarize_gtest):
    """[C3 functional] ncclBarrierSessionInitWorld_P builds the dense GIN
    barrier and ncclBarrierSessionSync_P syncs with the Put fence, over a live
    comm. The sync must wait, and must raise the signals of the GIN barrier
    the layout selects (dense with FULL GIN and more than one rank per node,
    rail otherwise) and no other. Same skip semantics as the GIN case.
    """
    proc, log = run_gin_mpi_gtest(
        "IRGinBarrierMPITest.C3_WorldBarrierSessionP_TwoRanks",
        "ir_world_barrier_p_mpi.log",
    )
    summarize_gtest(proc, log, "world hybrid barrier _P functional (2-rank)")


@pytest.mark.ir_device
@pytest.mark.mpi
def test_gin_data_path_p_functional_mpi(run_gin_mpi_gtest, summarize_gtest):
    """[C4 functional] GIN put, put_value, signal, flush, and the signal,
    counter and context _P shims over a live comm: each rank sends to the next
    one, and checks the data, signals and counters it ends up with. Same skip
    semantics as the GIN case.
    """
    proc, log = run_gin_mpi_gtest(
        "IRGinBarrierMPITest.C4_GinDataPathP_TwoRanks",
        "ir_gin_data_path_p_mpi.log",
    )
    summarize_gtest(proc, log, "GIN data path _P functional (2-rank)")


@pytest.mark.ir_device
@pytest.mark.gin_barrier
@pytest.mark.mpi
def test_gin_barrier_session_p_functional_mpi(run_gin_mpi_gtest, summarize_gtest):
    """[C5 functional] ncclGinBarrierSession{Init,Sync}_P over a live comm, on
    the world GIN barrier. The syncs must wait, and must raise one signal per
    rank with the Put fence and one per other rank without it. Same skip
    semantics as the GIN case.
    """
    proc, log = run_gin_mpi_gtest(
        "IRGinBarrierMPITest.C5_GinBarrierSessionP_TwoRanks",
        "ir_gin_barrier_p_mpi.log",
    )
    summarize_gtest(proc, log, "GIN barrier _P functional (2-rank)")


# Every device-API helper that does a system-scope 128-bit access. librccl_device.bc covers only
# the GIN proxy descriptor store: the LL all-to-all, flow LL/LL128 and hip_compat helpers are not in
# its public API. One kernel per helper, so the check can name the helper that regressed.
_B128_PROBE_SRC = r"""
#include "nccl.h"
#include "nccl_device.h"
// nccl_device.h pulls the flow helpers in only under __CUDACC_EXTENDED_LAMBDA__; they stand alone.
#include "nccl_device/impl/flow__ll_funcs.h"
#include "nccl_device/impl/flow__ll128_funcs.h"
#include "nccl_device/impl/lsa_flow__funcs.h"
extern "C" __global__ void compat_store(void* p, uint32_t a) { nccl_st_volatile_v4_u32(p, a, a + 1, a + 2, a + 3); }
extern "C" __global__ void compat_load(const void* p, uint32_t* o) {
  uint32_t a, b, c, d;
  nccl_ld_volatile_v4_u32(p, a, b, c, d);
  o[0] = a ^ b ^ c ^ d;
}
extern "C" __global__ void lla2a_store(uint32_t* p, uint32_t a) { amdLLA2aStoreLine(p, a, a + 1, a + 2, a + 3); }
extern "C" __global__ void lla2a_load(const uint32_t* p, uint32_t* o) {
  uint32_t a, b, c, d;
  amdLLA2aLoadLine(p, a, b, c, d);
  o[0] = a ^ b ^ c ^ d;
}
extern "C" __global__ void flow_ll_store(ncclLLFifoLine* p, uint64_t d, uint32_t f) { ncclFlowLLStore(p, d, f); }
extern "C" __global__ void flow_ll_load(ncclLLFifoLine* p, uint32_t f, uint32_t* abortFlag, uint64_t* o) {
  o[0] = ncclFlowLLLoad(p, f, abortFlag);
}
extern "C" __global__ void flow_ll128_store(uint64_t* p, uint64_t lo, uint64_t hi) { ncclFlowLL128Store128(p, lo, hi); }
extern "C" __global__ void flow_ll128_load(const uint64_t* p, uint64_t* o) {
  uint64_t lo, hi;
  ncclFlowLL128Load128(p, lo, hi);
  o[0] = lo ^ hi;
}
extern "C" __global__ void lsa_flow_post(uint64_t* p, uint64_t v) { ncclLsaFlowFence(); ncclLsaFlowStoreSignal(p, v); }
"""

_PROBE_KERNELS = ("compat_store", "compat_load", "lla2a_store", "lla2a_load",
                  "flow_ll_store", "flow_ll_load", "flow_ll128_store", "flow_ll128_load")
# 128-bit system-scope paths: hip_compat on gfx942/gfx950, flow LL store on gfx1250 (RCCL_LL_FIFO_SYS_SCOPE),
# flow LL load on all (RCCL_HAVE_SYS_B128).
_PROBE_B128_KERNELS = {
    "gfx942": set(_PROBE_KERNELS) - {"flow_ll_store"},
    "gfx950": set(_PROBE_KERNELS) - {"flow_ll_store"},
    "gfx1250": set(_PROBE_KERNELS) - {"compat_store", "compat_load"},
}

_LEGACY_B128 = r"@llvm\.amdgcn\.global\.(?:store|load)\.b128\b"


def _has_av_b128(paths, arch):
    """True if the compiler offers __builtin_amdgcn_av_{store,load}_b128 for `arch`; False if not, or if
    it cannot target `arch` at all."""
    proc = subprocess.run(
        [paths.AMDCLANGPP, "-x", "hip", "--cuda-device-only", f"--offload-arch={arch}", "-E", "-"],
        input="#if __has_builtin(__builtin_amdgcn_av_store_b128) && __has_builtin(__builtin_amdgcn_av_load_b128)\n"
        "RCCL_AV_B128_AVAILABLE\n#endif\n",
        capture_output=True, text=True,
    )
    return proc.returncode == 0 and "RCCL_AV_B128_AVAILABLE" in proc.stdout


def _kernel_bodies(ir):
    """Map each `define` in textual IR to its body."""
    return {m.group(1): m.group(2) for m in re.finditer(r"^define [^\n]*@(\w+)\([^\n]*\{\n(.*?)^\}", ir, re.S | re.M)}


def _compile_probe(paths, tmp_path, arch):
    """Textual IR of the b128 probe built for `arch` at -O3 against the hipified headers."""
    src = tmp_path / "b128_probe.hip"
    src.write_text(_B128_PROBE_SRC)
    # Build include/ first, as for llvm_ir: a GIN build copies the rocSHMEM headers there, not into the hipify tree.
    probe = subprocess.run(
        [paths.AMDCLANGPP, "-x", "hip", "--cuda-device-only", f"--offload-arch={arch}", "-O3",
         "-D__HIP_PLATFORM_AMD__=1", "-DNCCL_DEVICE_PERMIT_EXPERIMENTAL_CODE=1",
         f"-I{paths.GENERATED_INC}", f"-I{paths.HIPIFY_INC}", f"-I{os.path.join(paths.HIPIFY_INC, 'nccl_device')}",
         "-emit-llvm", "-S", "-o", "-", str(src)],
        capture_output=True, text=True,
    )
    assert probe.returncode == 0, f"compiling the b128 probe for {arch} failed:\n{probe.stderr[-2000:]}"
    return probe.stdout


@pytest.mark.ir_device
def test_b128_accesses_use_upstream_builtins(ir_bitcode, paths, tmp_path):
    """The device API's 128-bit system-scope accesses use __builtin_amdgcn_av_{store,load}_b128
    when the compiler has them. The AMD-only llvm.amdgcn.global.{store,load}.b128 they replace
    abort upstream-LLVM consumers such as Triton, while AMD's LLVM lowers both to the same
    instructions, so only the IR can tell them apart. Checks librccl_device.bc (the GIN proxy
    descriptor store) and a probe of the LL all-to-all, flow LL/LL128 and hip_compat helpers, which
    the bitcode does not contain. The probe is also compiled for gfx1250, where the flow LL FIFO
    takes its 128-bit path, when the compiler can target it.
    """
    if paths.ARCH not in _PROBE_B128_KERNELS:
        # RCCL_HAVE_AV_B128_BUILTINS (rccl_ptr.h) covers only these arches; others keep the 64-bit fallback.
        pytest.skip(f"the device API has no 128-bit system-scope path on {paths.ARCH}")
    if not _has_av_b128(paths, paths.ARCH):
        pytest.skip(f"compiler lacks __builtin_amdgcn_av_{{store,load}}_b128 for {paths.ARCH}")

    bitcode_ir = _disassemble(paths, ir_bitcode)
    legacy = sorted(set(re.findall(_LEGACY_B128, bitcode_ir)))
    assert not legacy, f"{ir_bitcode} still calls the AMD-only {legacy}; use RCCL_STORE_B128_SYS / RCCL_LOAD_B128_SYS"
    # Not vacuous: the GIN barrier's proxy descriptor writes are 128-bit stores.
    assert re.search(r"@llvm\.amdgcn\.av\.store\.b128", bitcode_ir), f"no 128-bit system-scope store in {ir_bitcode}"

    archs = [paths.ARCH] + (["gfx1250"] if paths.ARCH != "gfx1250" and _has_av_b128(paths, "gfx1250") else [])
    for arch in archs:
        bodies = _kernel_bodies(_compile_probe(paths, tmp_path, arch))
        assert set(_PROBE_KERNELS) <= set(bodies), f"{arch}: probe kernels missing from IR: {set(_PROBE_KERNELS) - set(bodies)}"
        legacy = {k for k in _PROBE_KERNELS if re.search(_LEGACY_B128, bodies[k])}
        assert not legacy, f"{arch}: these helpers still call the AMD-only global b128 builtins: {sorted(legacy)}"
        # Not vacuous: every helper with a 128-bit path on this arch must reach the av intrinsic.
        missing = {k for k in _PROBE_B128_KERNELS.get(arch, ()) if not re.search(r"@llvm\.amdgcn\.av\.(?:store|load)\.b128", bodies[k])}
        assert not missing, f"{arch}: no av b128 access in {sorted(missing)}"


# The flow LL poll load: one 128-bit load where RCCL_HAVE_SYS_B128, else two 64-bit atomic loads (gfx90a).
_POLL_LOAD = r"@llvm\.amdgcn\.(?:av|global)\.load\.b128[^\n]*metadata (![0-9]+)\)|load atomic i64, [^\n]*"


@pytest.mark.ir_device
def test_flow_ll_poll_reloads_at_system_scope(paths, tmp_path):
    """ncclFlowLLLoad reloads the FIFO line on every spin, at system scope: a load hoisted out of the loop or at a
    narrower scope spins on a stale line. Also pins the system-scope fence before the LSA Flow signal store.
    Compile-only, for the 128-bit arches and the gfx90a 64-bit fallback.
    """
    if not os.path.isdir(paths.HIPIFY_INC) or not os.access(paths.AMDCLANGPP, os.X_OK):
        pytest.skip(f"needs {paths.AMDCLANGPP} and the hipify-staged headers in {paths.HIPIFY_INC}")
    archs = ["gfx90a", "gfx942", "gfx950"] + (["gfx1250"] if _has_av_b128(paths, "gfx1250") else [])
    for arch in archs:
        ir = _compile_probe(paths, tmp_path, arch)
        body = _kernel_bodies(ir)["flow_ll_load"]
        blocks = re.split(r"^(?=\d+:)", body, flags=re.M)  # blocks[0] is the entry block
        loads = [(i, m) for i, block in enumerate(blocks) for m in re.finditer(_POLL_LOAD, block)]
        expected = 2 if arch == "gfx90a" else 1
        assert len(loads) == expected, f"{arch}: unexpected poll loads {[m.group(0) for _, m in loads]}"
        for i, m in loads:
            label = blocks[i].split(":", 1)[0]
            back_edge = any(re.search(rf"label %{label}\b", b) for b in blocks[i:]) if i > 0 else False
            assert back_edge, f"{arch}: the poll load is not inside the spin loop: {m.group(0)}"
            scope = re.search(rf"^{m.group(1)} = !\{{!\"(\w*)\"\}}", ir, re.M) if m.group(1) else None
            scope = scope.group(1) if scope else ("" if m.group(1) is None else "unknown")
            assert scope == "" and "syncscope" not in m.group(0), f"{arch}: poll load not at system scope: {m.group(0)}"
        post = _kernel_bodies(ir)["lsa_flow_post"]
        fenced = re.search(r"^\s*fence acq_rel\n\s*store atomic i64", post, re.M)
        assert fenced, f"{arch}: no system-scope fence before the LSA Flow signal store:\n{post}"
