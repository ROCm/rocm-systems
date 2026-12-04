# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for Triton backend discovery and launch wrappers."""

import importlib
import inspect
import sys
import types
from pathlib import Path
from typing import List

from ml_api_tracing.inject_roctx import marker_ranges
from ml_api_tracing.inject_roctx.backends import triton as triton_backend
from ml_api_tracing.marker_format import compose_marker


def scale_kernel(x_ptr, n, BLOCK_SIZE=256):
    """Stand-in kernel whose signature the launch tests bind to."""


def flag_kernel(scale, flag):
    """Stand-in kernel with scalar parameters only."""


class FindSpecWithout:
    """Behave like find_spec but report one name as missing."""

    def __init__(self, absent_name, real_find_spec):
        self.absent_name = absent_name
        self.real_find_spec = real_find_spec

    def __call__(self, name, *args, **kwargs):
        if name == self.absent_name:
            return None
        return self.real_find_spec(name, *args, **kwargs)


def test_triton_backend_skips_when_triton_missing(monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        FindSpecWithout("triton", real_find_spec),
    )

    warnings: List[tuple] = []
    monkeypatch.setattr(
        triton_backend, "console_warning", lambda *a: warnings.append(a)
    )

    triton_backend.TritonBackend().install()
    assert any(
        "Triton is not installed" in str(args[1]) for args in warnings if len(args) > 1
    )


def test_triton_backend_wraps_compiled_kernel_run(monkeypatch):
    """CompiledKernel.run is wrapped."""
    pushes: List[tuple] = []
    monkeypatch.setattr(
        marker_ranges,
        "push_scope",
        lambda marker, ctx, backend="", args="n/a": pushes.append((marker, backend)),
    )
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)
    monkeypatch.setattr(triton_backend._CoreState, "jit_function", None)

    class FakeCompiledKernel:
        name = "rk"

        def run(self, *a, **kw):
            return "ran"

    monkeypatch.setattr(
        triton_backend._CoreState, "compiled_kernel", FakeCompiledKernel
    )
    triton_backend.patch_triton_launcher()

    assert FakeCompiledKernel().run() == "ran"
    assert pushes == [("triton.CompiledKernel.rk", "triton")]


def test_triton_backend_wraps_jitfunction_run(monkeypatch):
    """JITFunction.run is wrapped for eager launches."""
    pushes: List[str] = []
    monkeypatch.setattr(
        marker_ranges,
        "push_scope",
        lambda marker, ctx, backend="", args="n/a": pushes.append(marker),
    )
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)
    monkeypatch.setattr(triton_backend._CoreState, "compiled_kernel", None)

    class FakeJIT:
        def __init__(self):
            self.fn = types.SimpleNamespace(__name__="add_kernel")

        def run(self, *a, **kw):
            return "launched"

    monkeypatch.setattr(triton_backend._CoreState, "jit_function", FakeJIT)
    triton_backend.patch_triton_launcher()

    assert FakeJIT().run() == "launched"
    assert pushes == ["triton.JITFunction.add_kernel"]


def test_triton_wrappers_pass_launch_keywords_named_like_wrapper_parameters(
    monkeypatch,
):
    """Launch keywords named like the wrapper parameters reach the kernel intact."""
    monkeypatch.setattr(marker_ranges, "push_scope", lambda *a, **kw: None)
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)
    received = {}

    class FakeJIT:
        def run(self, *args, **kwargs):
            received["method"] = (args, kwargs)

    class FakeCompiledKernel:
        name = "keywords"

        @property
        def run(self):
            def launch(*args, **kwargs):
                received["launcher"] = (args, kwargs)

            return launch

    monkeypatch.setattr(triton_backend._CoreState, "jit_function", FakeJIT)
    monkeypatch.setattr(
        triton_backend._CoreState, "compiled_kernel", FakeCompiledKernel
    )
    triton_backend.patch_triton_launcher()
    keywords = {"kernel": 1, "marker_prefix": 2, "launch_args": 3, "launch": 4}

    FakeJIT().run(7, **keywords)
    FakeCompiledKernel().run(8, **keywords)

    assert received["method"] == ((7,), keywords)
    assert received["launcher"] == ((8,), keywords)


def test_triton_backend_patch_is_idempotent(monkeypatch):
    """Patching twice does not re-wrap the launch entry point."""
    pushes: List[str] = []
    monkeypatch.setattr(
        marker_ranges,
        "push_scope",
        lambda marker, ctx, backend="", args="n/a": pushes.append(marker),
    )
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)

    class FakeJIT:
        name = "k"

        def run(self, *a, **kw):
            return "ran"

    monkeypatch.setattr(triton_backend._CoreState, "compiled_kernel", None)
    monkeypatch.setattr(triton_backend._CoreState, "jit_function", FakeJIT)

    triton_backend.patch_triton_launcher()
    wrapped_once = FakeJIT.__dict__["run"]
    triton_backend.patch_triton_launcher()

    assert FakeJIT.__dict__["run"] is wrapped_once, (
        "second patch re-wrapped the launcher"
    )
    assert FakeJIT().run() == "ran"
    assert pushes == ["triton.JITFunction.k"], "exactly one marker per launch"


def test_triton_backend_registers_framework_root(monkeypatch):
    """install() registers triton's package directory as a framework root."""
    monkeypatch.setattr(triton_backend, "_resolve_triton", lambda: True)
    monkeypatch.setattr(
        triton_backend.marker_ranges, "ensure_python_tier", lambda: True
    )
    monkeypatch.setattr(triton_backend, "patch_triton_launcher", lambda: None)

    fake_triton = types.ModuleType("triton")
    fake_triton.__file__ = "/opt/fake/triton/__init__.py"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)

    roots: List[str] = []
    monkeypatch.setattr(
        triton_backend.marker_ranges, "add_framework_root", lambda p: roots.append(p)
    )

    triton_backend.TritonBackend().install()
    assert roots == ["/opt/fake/triton"]


def test_triton_backend_skips_when_python_tier_unavailable(monkeypatch):
    monkeypatch.setattr(triton_backend, "_resolve_triton", lambda: True)
    monkeypatch.setattr(
        triton_backend.marker_ranges, "ensure_python_tier", lambda: False
    )

    patched: List[bool] = []
    monkeypatch.setattr(
        triton_backend, "patch_triton_launcher", lambda: patched.append(True)
    )
    warnings: List[tuple] = []
    monkeypatch.setattr(
        triton_backend, "console_warning", lambda *a: warnings.append(a)
    )

    triton_backend.TritonBackend().install()
    assert patched == []
    assert any("ROCTX bindings not found" in str(a[1]) for a in warnings if len(a) > 1)


def test_extract_kernel_name_prefers_attr_then_meta_then_fn():
    named = types.SimpleNamespace(name="direct")
    assert triton_backend._extract_kernel_name(named) == "direct"

    meta = types.SimpleNamespace(metadata={"name": "meta_name"})
    assert triton_backend._extract_kernel_name(meta) == "meta_name"

    via_fn = types.SimpleNamespace(fn=types.SimpleNamespace(__name__="fn_name"))
    assert triton_backend._extract_kernel_name(via_fn) == "fn_name"

    assert (
        triton_backend._extract_kernel_name(types.SimpleNamespace())
        == "<triton_kernel>"
    )


def test_launcher_marker_attributes_actual_recording_frames_to_user(monkeypatch):
    markers = []
    pops = []
    monkeypatch.setattr(marker_ranges._CoreState, "range_push", markers.append)
    monkeypatch.setattr(
        marker_ranges._CoreState, "range_pop", lambda: pops.append("pop")
    )
    monkeypatch.setattr(marker_ranges._thread_local, "depth", 0, raising=False)
    caller_line = inspect.currentframe().f_lineno + 1
    value = triton_backend._run_with_marker(
        types.SimpleNamespace(name="kernel"),
        "triton.CompiledKernel",
        lambda kernel, call_args, call_kwargs: "n/a",
        lambda: "launched",
        (),
        {},
    )
    assert value == "launched"
    assert markers == [
        compose_marker(
            "triton.CompiledKernel.kernel",
            f"{Path(__file__).name}:{caller_line}",
            backend="triton",
        )
    ]
    assert pops == ["pop"]


def test_jit_launch_args_fills_defaults_and_skips_launch_options():
    kernel = types.SimpleNamespace(signature=inspect.signature(scale_kernel))
    tensor = types.SimpleNamespace(shape=(8,), dtype="float32")
    args = triton_backend._jit_launch_args(
        kernel, (tensor, 8), {"grid": (8,), "num_warps": 4}
    )
    assert args == "(x_ptr=float32[8], n=8, BLOCK_SIZE=256)"


def test_jit_launch_args_keyword_wins_over_default():
    kernel = types.SimpleNamespace(signature=inspect.signature(scale_kernel))
    args = triton_backend._jit_launch_args(kernel, (), {"BLOCK_SIZE": 128})
    assert args == "(BLOCK_SIZE=128)"


def test_jit_launch_args_renders_constexpr_value():
    kernel = types.SimpleNamespace(signature=inspect.signature(scale_kernel))
    constexpr = types.SimpleNamespace(value=64)
    args = triton_backend._jit_launch_args(kernel, (), {"BLOCK_SIZE": constexpr})
    assert args == "(BLOCK_SIZE=64)"


def test_jit_launch_args_renders_float_and_bool():
    kernel = types.SimpleNamespace(signature=inspect.signature(flag_kernel))
    args = triton_backend._jit_launch_args(kernel, (0.5, True), {})
    assert args == "(scale=0.5, flag=True)"


def test_compiled_launch_args_skips_launcher_values():
    kernel = types.SimpleNamespace(
        src=types.SimpleNamespace(
            fn=types.SimpleNamespace(signature=inspect.signature(scale_kernel))
        )
    )
    tensor = types.SimpleNamespace(shape=(8,), dtype="float32")
    launcher_values = (1, 1, 1, None, None, None, None, None, None)
    args = triton_backend._compiled_launch_args(
        kernel, (*launcher_values, tensor, 8, 256), {}
    )
    assert args == "(x_ptr=float32[8], n=8, BLOCK_SIZE=256)"


def test_run_with_marker_records_n_a_when_launch_args_fail(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        marker_ranges,
        "push_scope",
        lambda marker, ctx, backend="", args="n/a": recorded.append(args),
    )
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)

    value = triton_backend._run_with_marker(
        types.SimpleNamespace(name="kernel"),
        "triton.JITFunction",
        triton_backend._jit_launch_args,
        lambda: "launched",
        (),
        {},
    )

    assert value == "launched"
    assert recorded == ["n/a"]


def test_triton_wrap_records_kernel_arguments_on_marker(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        marker_ranges,
        "push_scope",
        lambda marker, ctx, backend="", args="n/a": recorded.append(args),
    )
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)
    monkeypatch.setattr(triton_backend._CoreState, "compiled_kernel", None)

    class FakeJIT:
        signature = inspect.signature(scale_kernel)

        def run(self, *a, **kw):
            return "launched"

    monkeypatch.setattr(triton_backend._CoreState, "jit_function", FakeJIT)
    triton_backend.patch_triton_launcher()

    tensor = types.SimpleNamespace(shape=(2, 4), dtype="float32")
    assert FakeJIT().run(tensor, 8, grid=(8,), warmup=False) == "launched"
    assert recorded == ["(x_ptr=float32[2x4], n=8, BLOCK_SIZE=256)"]


def test_triton_wrap_records_compiled_kernel_arguments(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        marker_ranges,
        "push_scope",
        lambda marker, ctx, backend="", args="n/a": recorded.append((marker, args)),
    )
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)
    monkeypatch.setattr(triton_backend._CoreState, "jit_function", None)

    class FakeCompiledKernel:
        name = "rk"

        def __init__(self):
            self.src = types.SimpleNamespace(
                fn=types.SimpleNamespace(signature=inspect.signature(scale_kernel))
            )

        @property
        def run(self):
            def launch(*args, **kwargs):
                return "ran"

            return launch

    monkeypatch.setattr(
        triton_backend._CoreState, "compiled_kernel", FakeCompiledKernel
    )
    triton_backend.patch_triton_launcher()

    tensor = types.SimpleNamespace(shape=(2, 4), dtype="float32")
    launcher_values = (1, 1, 1, None, None, None, None, None, None)
    assert FakeCompiledKernel().run(*launcher_values, tensor, 8, 128) == "ran"
    assert recorded == [
        ("triton.CompiledKernel.rk", "(x_ptr=float32[2x4], n=8, BLOCK_SIZE=128)")
    ]
