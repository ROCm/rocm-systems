# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CPU-only tests for bitcode resolution and slimming in ``_bitcode.py``,
and for the bitcode checks in ``_flydsl_bitcode_checks.py``.

``_bitcode.py`` is loaded by path, as in the other flydsl tests.  The text
checks need no tools; ``test_slim_*`` needs ``llvm-as``, ``llvm-dis`` and
``opt`` from ``$ROCM_PATH`` or ``$PATH`` and skips without them.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import stat
import subprocess
import types
import warnings
from pathlib import Path

import pytest

from _flydsl_bitcode_checks import have_symbols, nonscalar_shims

_BITCODE_PY = (Path(__file__).resolve().parents[1]
               / "nccl" / "core" / "device" / "flydsl" / "_bitcode.py")


def _load():
    spec = importlib.util.spec_from_file_location("_rccl_bitcode_slim_ut", _BITCODE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load()


@pytest.fixture(autouse=True)
def slim_cache_dir(monkeypatch, tmp_path):
    # Keep slims out of the real ~/.cache, and per-process fallbacks out of /tmp.
    d = tmp_path / "slim-cache"
    monkeypatch.setenv(B.SLIM_CACHE_ENV, str(d))
    monkeypatch.delenv(B.B128_STORE_ENV, raising=False)
    # 0700 like a real $TMPDIR: the fallback refuses a parent others can write,
    # and under umask 002 a plain mkdir() would be group-writable.
    (tmp_path / "tmp").mkdir(mode=0o700)
    monkeypatch.setattr(B.tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.setattr(B, "_fallback_dir", None)
    return d


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

@pytest.fixture
def rccl_home_bc(monkeypatch, tmp_path):
    bc = tmp_path / "home" / "lib" / "librccl_device.bc"
    bc.parent.mkdir(parents=True)
    bc.write_bytes(b"")
    monkeypatch.setenv("RCCL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("RCCL_DEVICE_BC", raising=False)
    return bc


def test_explicit_bitcode_wins(monkeypatch, tmp_path, rccl_home_bc):
    explicit = tmp_path / "mine.bc"
    explicit.write_bytes(b"")
    monkeypatch.setenv("RCCL_DEVICE_BC", str(explicit))
    assert B.find_bitcode() == explicit
    monkeypatch.delenv("RCCL_DEVICE_BC")
    assert B.find_bitcode() == rccl_home_bc


def test_installed_bitcode_is_found_under_lib_rccl(monkeypatch, tmp_path, rccl_home_bc):
    rccl_home_bc.unlink()
    installed = tmp_path / "rocm" / "lib" / "rccl" / "librccl_device.bc"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    assert B.find_bitcode() == installed
    # Under one root, the installed location wins over a build tree's lib/.
    (tmp_path / "rocm" / "lib" / "librccl_device.bc").write_bytes(b"")
    assert B.find_bitcode() == installed


def test_missing_explicit_bitcode_raises(monkeypatch, tmp_path, rccl_home_bc):
    # $RCCL_HOME has a bitcode; it must not be picked silently instead.
    monkeypatch.setenv("RCCL_DEVICE_BC", str(tmp_path / "missing.bc"))
    with pytest.raises(B.RcclBitcodeError, match=r"\$RCCL_DEVICE_BC .* not a file"):
        B.find_bitcode()


# ---------------------------------------------------------------------------
# Text checks behind _verify_slim
# ---------------------------------------------------------------------------

# 2.32 parameters carry captures(none) and initializes((0, 8)), whose
# parentheses must not end the parameter list early.
_PTR = "ptr addrspace(1) noundef captures(none) initializes((0, 8)) %a"
_STRUCT = '%"struct.ncclCoopAny::Storage" %s'
_BYVAL = f"define hidden void @f({_PTR}, {_STRUCT}, <4 x i32> %v) #0 {{\n  ret void\n}}\n"
_PTR_ONLY = f"define hidden void @g({_PTR}) #0 {{\n  ret void\n}}\n"


def test_params_balances_attribute_parens():
    params = B._params(B._DEFINE_RE.findall(_BYVAL)[0])
    assert params == [_PTR, _STRUCT, "<4 x i32> %v"]


def test_check_slim_ir_rejects_struct_by_value():
    with pytest.raises(B.RcclBitcodeError, match="struct-by-value"):
        B._check_slim_ir(_BYVAL, ["f"])


def test_check_slim_ir_accepts_pointer_params_and_reports_missing_symbols():
    B._check_slim_ir(_PTR_ONLY, ["g"])
    with pytest.raises(B.RcclBitcodeError, match="dropped requested symbols: h"):
        B._check_slim_ir(_PTR_ONLY, ["g", "h"])


def test_strip_retain_pins():
    text = ('@llvm.used = appending global [1 x ptr] [ptr @f], section "llvm.metadata"\n'
            '@llvm.compiler.used = appending global [1 x ptr] [ptr @f], section "llvm.metadata"\n'
            "@kept = global i32 0\n"
            'attributes #0 = { nounwind "retain" }\n')
    out = B._strip_retain_pins(text)
    assert "@llvm.used" not in out and "@llvm.compiler.used" not in out
    assert "@kept = global i32 0" in out
    assert '"retain"' not in out and "nounwind" in out


# ---------------------------------------------------------------------------
# Checks the GPU tests gate on
# ---------------------------------------------------------------------------

def test_gates_raise_on_an_unusable_explicit_bitcode(monkeypatch, tmp_path):
    """A bad ``$RCCL_DEVICE_BC`` is an error; no bitcode at all is a skip."""
    monkeypatch.setenv("RCCL_DEVICE_BC", str(tmp_path / "missing.bc"))
    with pytest.raises(B.RcclBitcodeError, match=r"RCCL_DEVICE_BC"):
        have_symbols(B, ["ncclDevComm_Rank"])
    monkeypatch.delenv("RCCL_DEVICE_BC")
    monkeypatch.setenv("RCCL_HOME", str(tmp_path))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    assert not have_symbols(B, ["ncclDevComm_Rank"])


@pytest.mark.parametrize("param,ok", [
    ("i32 noundef %0", True), ("ptr noundef captures(none) %0", True),
    ("%struct.ncclTeam %0", False), ("[2 x i32] %0", False), ("{ i32, i32 } %0", False),
    ("<{ i32, i8 }> %0", False), ("ptr byval(%struct.ncclTeam) align 4 %0", False),
])
def test_nonscalar_shims_finds_every_by_value_form(param, ok):
    shims, bad = nonscalar_shims(B, f"define void @ncclFoo_P(ptr %s, {param}, i32 %1) #0 {{\n")
    assert len(shims) == 1 and (not bad) == ok


# ---------------------------------------------------------------------------
# Stable slim path (no tools: _llvm_tool returns stand-in files)
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_tools(monkeypatch, tmp_path):
    tools = {}
    for name in B._SLIM_TOOLS:
        path = tmp_path / "tools" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(name)
        tools[name] = str(path)
    monkeypatch.setattr(B, "_llvm_tool", lambda name: tools[name])
    return tools


@pytest.fixture
def fake_bc(tmp_path):
    bc = tmp_path / "librccl_device.bc"
    bc.write_bytes(b"BC\xc0\xde first build")
    return bc


def test_slim_path_is_stable_and_keyed_by_contents(fake_bc, fake_tools, slim_cache_dir):
    # FlyDSL's JIT cache key hashes the link path, so every process must get
    # the same one for the same inputs.
    path = B._slim_cache_path(fake_bc, ("a", "b"), "atomic", fake_tools)
    assert path.parent == slim_cache_dir
    assert B._slim_cache_path(fake_bc, ("a", "b"), "atomic", fake_tools) == path

    paths = [
        path,
        B._slim_cache_path(fake_bc, ("a",), "atomic", fake_tools),
        B._slim_cache_path(fake_bc, ("a", "b"), "nontemporal", fake_tools),
    ]
    fake_bc.write_bytes(b"BC\xc0\xde rebuilt in place")
    paths.append(B._slim_cache_path(fake_bc, ("a", "b"), "atomic", fake_tools))
    Path(fake_tools["opt"]).write_text("opt from another SDK")
    paths.append(B._slim_cache_path(fake_bc, ("a", "b"), "atomic", fake_tools))
    assert len(set(paths)) == len(paths)


def test_later_process_reuses_the_published_slim(fake_bc, fake_tools, monkeypatch):
    # A file at the stable path is one an earlier process published whole.
    path = B._slim_cache_path(fake_bc, ("keep",), "atomic", fake_tools)
    path.write_bytes(b"slim")
    B._SLIM_CACHE.clear()  # as in a new process

    def rebuild(cmd, what):
        raise RuntimeError(f"rebuilt with {what}")

    monkeypatch.setattr(B, "_run", rebuild)
    assert B.slim_bitcode(fake_bc, ["keep"]) == path
    with pytest.raises(RuntimeError, match="rebuilt with llvm-dis"):
        B.slim_bitcode(fake_bc, ["keep"], cache=False)
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_cache_dir_defaults_under_xdg_cache_home(monkeypatch, tmp_path):
    monkeypatch.delenv(B.SLIM_CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert B._slim_cache_dir() == tmp_path / "xdg" / "nccl4py" / "flydsl"


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX ownership and modes")
def test_unusable_default_falls_back_to_a_private_per_process_dir(monkeypatch, tmp_path):
    # Like a login node whose /home belongs to a regular user: the default
    # location fails the parent check, so the loader warns and goes on.
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.delenv(B.SLIM_CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(shared))
    with pytest.warns(RuntimeWarning, match=rf"writable by others(.|\n)*{B.SLIM_CACHE_ENV}"):
        d = B._slim_cache_dir()
    assert d.parent == (tmp_path / "tmp").resolve()
    assert d.stat().st_mode & 0o777 == 0o700
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # warned once per process
        assert B._slim_cache_dir() == d


def _unusable_default(monkeypatch, tmp_path):
    """Point the default cache location under a regular file, so it cannot be created."""
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("")
    monkeypatch.delenv(B.SLIM_CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(not_a_dir))


def test_default_that_cannot_be_created_falls_back(monkeypatch, tmp_path):
    _unusable_default(monkeypatch, tmp_path)
    with pytest.warns(RuntimeWarning, match="cannot create"):
        assert B._slim_cache_dir().parent == (tmp_path / "tmp").resolve()


def test_no_home_directory_falls_back(monkeypatch, tmp_path):
    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv(B.SLIM_CACHE_ENV)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(B.Path, "home", staticmethod(no_home))
    with pytest.warns(RuntimeWarning, match="home directory"):
        assert B._slim_cache_dir().parent == (tmp_path / "tmp").resolve()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX ownership and modes")
def test_fallback_under_an_unsafe_tmpdir_raises(monkeypatch, tmp_path):
    # $TMPDIR may be writable by others; the fallback gets the same checks.
    shared = tmp_path / "shared-tmp"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.setattr(B.tempfile, "tempdir", str(shared))
    _unusable_default(monkeypatch, tmp_path)
    with pytest.raises(B.RcclBitcodeError, match=r"cannot create(.|\n)*fallback is unusable too"):
        B._slim_cache_dir()
    assert list(shared.iterdir()) == []  # the rejected directory is removed


def test_fallback_is_removed_at_exit_only_by_its_creator(monkeypatch, tmp_path):
    # A forked child inherits the exit handler; it must not delete the
    # directory its parent is still using.
    registered = []
    monkeypatch.setattr(B.atexit, "register", lambda fn, *args: registered.append((fn, args)))
    _unusable_default(monkeypatch, tmp_path)
    with pytest.warns(RuntimeWarning):
        d = B._slim_cache_dir()
    [(fn, args)] = registered
    creator = B.os.getpid()
    with monkeypatch.context() as m:
        m.setattr(B.os, "getpid", lambda: creator + 1)  # as in a forked child
        fn(*args)
    assert d.is_dir()
    fn(*args)  # in the creating process
    assert not d.exists()


def test_explicit_cache_dir_never_falls_back(monkeypatch, tmp_path):
    # Ignoring a directory the user named would hide the misconfiguration.
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("")
    monkeypatch.setenv(B.SLIM_CACHE_ENV, str(not_a_dir / "cache"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(B.RcclBitcodeError, match="cannot create"):
            B._slim_cache_dir()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX ownership and modes")
def test_cache_dir_must_be_private(monkeypatch, tmp_path, slim_cache_dir):
    assert B._slim_cache_dir().stat().st_mode & 0o777 == 0o700
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.setenv(B.SLIM_CACHE_ENV, str(shared))
    with pytest.raises(B.RcclBitcodeError, match="not writable by group or others"):
        B._slim_cache_dir()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX ownership and modes")
def test_cache_dir_symlink_is_resolved(monkeypatch, tmp_path):
    # Checked and returned as the real directory, so repointing the link
    # after the check cannot redirect later reads.
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setenv(B.SLIM_CACHE_ENV, str(link))
    assert B._slim_cache_dir() == real.resolve()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX ownership and modes")
def test_cache_dir_under_a_shared_parent_needs_the_sticky_bit(monkeypatch, tmp_path):
    # Others who can write the parent could rename the directory away and
    # put their own in its place, unless the sticky bit stops them.
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.setenv(B.SLIM_CACHE_ENV, str(shared / "mine"))
    with pytest.raises(B.RcclBitcodeError, match="is writable by others"):
        B._slim_cache_dir()
    shared.chmod(0o1777)
    assert B._slim_cache_dir() == (shared / "mine").resolve()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX ownership and modes")
def test_missing_components_are_created_0700_under_umask_002(monkeypatch, tmp_path):
    # mkdir(parents=True) would give the parents 0775 here, which the parent
    # check rejects unless the group is this user's own.
    monkeypatch.delenv(B.SLIM_CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    old = os.umask(0o002)
    try:
        d = B._slim_cache_dir()
    finally:
        os.umask(old)
    for p in (tmp_path / "xdg", tmp_path / "xdg" / "nccl4py", d):
        assert p.stat().st_mode & 0o777 == 0o700, p


_ME, _OTHER = 1000, 2000


def _dir_stat(mode, uid, gid=4242):
    return os.stat_result((stat.S_IFDIR | mode, 0, 0, 1, uid, gid, 0, 0, 0, 0))


@pytest.mark.parametrize("mode,uid,want", [
    (0o755, 0, None),                       # root's, like /home
    (0o1777, 0, None),                      # /tmp
    (0o700, _ME, None),
    (0o755, _OTHER, "owned by uid"),        # its owner can rename entries
    (0o1777, _OTHER, "owned by uid"),       # the sticky bit does not stop the owner
    (0o775, 0, "writable by group"),
    (0o777, _ME, "writable by others"),
])
def test_parent_must_belong_to_root_or_this_user_and_be_closed(monkeypatch, mode, uid, want):
    monkeypatch.setattr(B, "_private_group", lambda gid: False)
    why = B._open_to_others(_dir_stat(mode, uid), (0, _ME), sticky_ok=True)
    assert (why is None) if want is None else (want in why)


def test_cache_dir_itself_gets_no_sticky_exception(monkeypatch):
    monkeypatch.setattr(B, "_private_group", lambda gid: False)
    assert "writable by others" in B._open_to_others(_dir_stat(0o1777, _ME), (_ME,), sticky_ok=False)


def test_group_write_is_allowed_only_for_the_private_group(monkeypatch):
    monkeypatch.setattr(B, "_private_group", lambda gid: gid == 4242)
    assert B._open_to_others(_dir_stat(0o775, _ME, gid=4242), (_ME,), sticky_ok=False) is None
    assert "writable by group" in B._open_to_others(
        _dir_stat(0o775, _ME, gid=4243), (_ME,), sticky_ok=False)


@pytest.mark.skipif(not hasattr(os, "getgid"), reason="POSIX groups")
@pytest.mark.parametrize("name,members,want", [
    ("alice", [], True),
    ("alice", ["alice"], True),
    ("alice", ["alice", "bob"], False),
    ("users", [], False),
])
def test_private_group_is_named_after_the_user_with_no_other_members(monkeypatch, name, members, want):
    monkeypatch.setattr(B, "pwd", types.SimpleNamespace(
        getpwuid=lambda uid: types.SimpleNamespace(pw_name="alice")))
    monkeypatch.setattr(B, "grp", types.SimpleNamespace(
        getgrgid=lambda gid: types.SimpleNamespace(gr_name=name, gr_mem=members)))
    assert B._private_group(os.getgid()) is want
    assert B._private_group(os.getgid() + 1) is False  # not this user's primary group


def _fake_build(monkeypatch, ir):
    """Stand-ins for the LLVM steps: the bitcode is ``ir`` as text, and opt copies."""
    def run(cmd, what):
        if what == "llvm-dis":
            Path(cmd[-1]).write_text(ir)
        elif what == "llvm-as":
            shutil.copyfile(cmd[1], cmd[-1])
        else:
            shutil.copyfile(cmd[-3], cmd[-1])

    monkeypatch.setattr(B, "_run", run)
    monkeypatch.setattr(B, "_verify_slim", lambda out, wanted: None)


def test_each_out_call_builds_its_own_store_mode(fake_bc, fake_tools, monkeypatch, tmp_path):
    # Calls naming one out= overwrite one file, so none may be served from
    # the in-process cache.
    _fake_build(monkeypatch, _PINNED)
    out = tmp_path / "out.bc"
    for mode, want in (("atomic", "store atomic"), ("nontemporal", "!nontemporal"),
                       ("atomic", "store atomic")):
        assert B.slim_bitcode(fake_bc, ["keep"], out=out, store_mode=mode) == out
        assert want in out.read_text(), mode


def test_slim_lands_in_the_fallback_dir(fake_bc, fake_tools, monkeypatch, tmp_path):
    _fake_build(monkeypatch, _PINNED)
    _unusable_default(monkeypatch, tmp_path)
    with pytest.warns(RuntimeWarning, match="for this process instead"):
        slim = B.slim_bitcode(fake_bc, ["keep"])
    assert slim.parent.parent == (tmp_path / "tmp").resolve()
    assert "store atomic" in slim.read_text()


# ---------------------------------------------------------------------------
# End-to-end slimming (skips without the tools)
# ---------------------------------------------------------------------------

# @drop takes a struct by value and is pinned by @llvm.used, like the
# NCCL_IR_EXPORT thunks: it is only dead-stripped once the pin is gone.
_PINNED = """\
%struct.S = type { [16 x i8] }

@llvm.used = appending global [2 x ptr] [ptr @keep, ptr @drop], section "llvm.metadata"

declare void @llvm.amdgcn.global.store.b128(ptr addrspace(1) writeonly, <4 x i32>, metadata)

define void @keep(ptr addrspace(1) %p, <4 x i32> %v) {
  call void @llvm.amdgcn.global.store.b128(ptr addrspace(1) %p, <4 x i32> %v, metadata !0)
  ret void
}

define void @drop(%struct.S %s) {
  ret void
}

!0 = !{!""}
"""


def _tool(name):
    try:
        path = B._llvm_tool(name)
    except B.RcclBitcodeError:
        pytest.skip(f"{name} not found under $ROCM_PATH or on $PATH")
    res = subprocess.run([path, "--version"], capture_output=True, text=True)
    ver = re.search(r"LLVM version (\d+)", res.stdout)
    if not ver or int(ver.group(1)) < 15:
        pytest.skip(f"{path} predates opaque pointers")
    return path


@pytest.fixture
def pinned_bc(tmp_path):
    llvm_as = _tool("llvm-as")
    _tool("llvm-dis")
    _tool("opt")
    ll = tmp_path / "pinned.ll"
    ll.write_text(_PINNED)
    bc = tmp_path / "pinned.bc"
    subprocess.run([llvm_as, str(ll), "-o", str(bc)], check=True)
    return bc


def test_slim_strips_pins_then_dead_strips(pinned_bc, monkeypatch, slim_cache_dir):
    monkeypatch.setenv("RCCL_DEVICE_BC", str(pinned_bc))
    atomic_bc = B.resolve(["keep"], check=False)
    assert atomic_bc.parent == slim_cache_dir
    atomic_ir = B._disassemble(atomic_bc)
    assert "@keep(" in atomic_ir and "@drop" not in atomic_ir
    assert "store atomic" in atomic_ir and "!nontemporal" not in atomic_ir
    B._SLIM_CACHE.clear()  # as in a new process
    assert B.resolve(["keep"], check=False) == atomic_bc

    nt_bc = B.resolve(["keep"], check=False, store_mode="nontemporal")
    assert nt_bc != atomic_bc
    nt_ir = B._disassemble(nt_bc)
    assert "!nontemporal" in nt_ir and "store atomic" not in nt_ir


def test_slim_writes_each_requested_out(pinned_bc, tmp_path):
    outs = [tmp_path / "out" / "a.bc", tmp_path / "out" / "b.bc"]
    outs[0].parent.mkdir()
    for out in outs:
        assert B.slim_bitcode(pinned_bc, ["keep"], out=out) == out
        assert out.is_file()
    assert sorted(p.name for p in outs[0].parent.iterdir()) == ["a.bc", "b.bc"]
