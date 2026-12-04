# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for JAX backend discovery and entry-point wrappers."""

import importlib
import sys
import threading
import types
from typing import List

import pytest

from ml_api_tracing.inject_roctx import marker_ranges
from ml_api_tracing.inject_roctx.backends import jax as jax_backend

FAKE_JAX_PACKAGE_INIT = "/opt/fake/jax/__init__.py"


def fake_compiled_type():
    class PjitFunction:
        def __init__(self, name, body=None):
            self.__name__ = name
            self.body = body

        def __call__(self, *args, **kwargs):
            if self.body is not None:
                return self.body(*args, **kwargs)
            return None

    return PjitFunction


def fake_primitive_type():
    class FakePrimitive:
        def __init__(self, name):
            self.name = name

        def bind_with_trace(self, *args, **kwargs):
            self.bind_kwargs = kwargs
            return None

    return FakePrimitive


def install_fake_jax(monkeypatch, jax_package_init=FAKE_JAX_PACKAGE_INIT):
    compiled_type = fake_compiled_type()
    primitive_type = fake_primitive_type()

    def fake_jit(fun, *args, **kwargs):
        name = getattr(fun, "__name__", "<unknown>")
        return compiled_type(name, body=fun)

    def fake_pmap(fun, *args, **kwargs):
        name = getattr(fun, "__name__", "<unknown>")

        def mapped(*mapped_args, **mapped_kwargs):
            return fun(*mapped_args, **mapped_kwargs)

        mapped.__name__ = name
        mapped.lower = lambda *args, **kwargs: "lowered"
        mapped.factory_kwargs = kwargs
        return mapped

    def fake_shard_map(fun=None, /, **kwargs):
        if fun is None:
            return lambda user_fun: fake_shard_map(user_fun, **kwargs)
        name = getattr(fun, "__name__", "<unknown>")

        def mapped(*mapped_args, **mapped_kwargs):
            return fun(*mapped_args, **mapped_kwargs)

        mapped.__name__ = name
        return mapped

    jax_mod = types.ModuleType("jax")
    jax_mod.__file__ = jax_package_init
    jax_mod.jit = fake_jit
    jax_mod.pmap = fake_pmap
    jax_mod.shard_map = fake_shard_map
    extend = types.ModuleType("jax.extend")
    extend_core = types.ModuleType("jax.extend.core")
    extend_core.Primitive = primitive_type
    monkeypatch.setitem(sys.modules, "jax", jax_mod)
    monkeypatch.setitem(sys.modules, "jax.extend", extend)
    monkeypatch.setitem(sys.modules, "jax.extend.core", extend_core)
    monkeypatch.setattr(
        jax_backend.importlib.util,
        "find_spec",
        lambda name, package=None: types.SimpleNamespace() if name == "jax" else None,
    )
    return jax_mod, compiled_type, primitive_type


def reset_jax_core_state():
    jax_backend._CoreState = jax_backend._JaxState()
    jax_backend._jax_thread_local.in_range = False


def install_jax_backend(monkeypatch, python_tier=True):
    reset_jax_core_state()
    jax_mod, compiled_type, primitive_type = install_fake_jax(monkeypatch)
    monkeypatch.setattr(marker_ranges, "ensure_python_tier", lambda: python_tier)
    monkeypatch.setattr(marker_ranges, "add_framework_root", lambda path: None)
    jax_backend.JaxBackend().install()
    return jax_mod, compiled_type, primitive_type


def record_scopes(monkeypatch):
    pushes = []

    def push(marker, location, backend="", args="n/a"):
        pushes.append({"marker": marker, "backend": backend, "location": location})

    monkeypatch.setattr(marker_ranges, "push_scope", push)
    monkeypatch.setattr(marker_ranges, "pop_scope", lambda: None)
    return pushes


def test_jax_backend_skips_when_jax_missing(monkeypatch, find_spec_without):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        find_spec_without("jax", real_find_spec),
    )

    warnings: List[tuple] = []
    monkeypatch.setattr(
        jax_backend, "console_warning", lambda *args: warnings.append(args)
    )

    jax_backend.JaxBackend().install()
    assert any(
        "JAX is not installed" in str(args[1]) for args in warnings if len(args) > 1
    )


def test_jax_backend_warns_when_import_fails(monkeypatch):
    warnings: List[tuple] = []
    monkeypatch.setattr(
        jax_backend, "console_warning", lambda *args: warnings.append(args)
    )
    monkeypatch.setattr(
        jax_backend.importlib.util,
        "find_spec",
        lambda name, package=None: types.SimpleNamespace() if name == "jax" else None,
    )

    def fail_jax_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "jax" or name.startswith("jax."):
            raise ImportError("broken jax")
        return importlib.__import__(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fail_jax_import)
    jax_backend.JaxBackend().install()
    messages = [str(args[1]) for args in warnings if len(args) > 1]
    assert any("Could not import jax" in message for message in messages)
    assert all("JAX is not installed" not in message for message in messages)


def test_jax_backend_skips_when_python_tier_unavailable(monkeypatch):
    monkeypatch.setattr(jax_backend, "_resolve_jax", lambda: True)
    monkeypatch.setattr(jax_backend.marker_ranges, "ensure_python_tier", lambda: False)

    patched: List[bool] = []
    monkeypatch.setattr(
        jax_backend, "_patch_jax_entry_points", lambda: patched.append(True)
    )
    warnings: List[tuple] = []
    monkeypatch.setattr(
        jax_backend, "console_warning", lambda *args: warnings.append(args)
    )

    jax_backend.JaxBackend().install()
    assert patched == []
    assert any(
        "ROCTX bindings not found" in str(args[1]) for args in warnings if len(args) > 1
    )


def test_jax_backend_registers_framework_root(monkeypatch):
    reset_jax_core_state()
    monkeypatch.setattr(jax_backend, "_resolve_jax", lambda: True)
    monkeypatch.setattr(jax_backend.marker_ranges, "ensure_python_tier", lambda: True)
    monkeypatch.setattr(jax_backend, "_patch_jax_entry_points", lambda: None)

    fake_jax = types.ModuleType("jax")
    fake_jax.__file__ = "/opt/fake/jax/__init__.py"
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    roots: List[str] = []
    monkeypatch.setattr(
        jax_backend.marker_ranges, "add_framework_root", lambda path: roots.append(path)
    )

    jax_backend.JaxBackend().install()
    assert roots == ["/opt/fake/jax"]


def test_jax_jit_call_emits_jit_marker_with_caller_location(monkeypatch):
    jax_mod, compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    def train_step(value):
        return value

    compiled = jax_mod.jit(train_step)
    assert isinstance(compiled, compiled_type)
    assert compiled(1) == 1
    assert [item["marker"] for item in pushes] == ["jax.jit.train_step"]
    assert pushes[0]["backend"] == "jax"
    assert pushes[0]["location"].startswith("test_jax.py:")


def test_jax_compiled_call_forwards_compiled_marker_and_original_keywords(monkeypatch):
    _jax_mod, compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)
    received = []

    def keyword_payload(*args, **kwargs):
        received.append((args, kwargs))
        return kwargs["compiled"]

    compiled = compiled_type("keyword_payload", body=keyword_payload)
    assert compiled(compiled=1, marker="user", original="user_original") == 1
    assert received == [
        ((), {"compiled": 1, "marker": "user", "original": "user_original"})
    ]
    assert [item["marker"] for item in pushes] == ["jax.jit.keyword_payload"]


def test_compiled_function_name_falls_back_to_wrapped_then_unknown():
    wrapped = types.SimpleNamespace(
        __name__=None, __wrapped__=types.SimpleNamespace(__name__="inner")
    )
    assert jax_backend._compiled_function_name(wrapped) == "inner"
    assert jax_backend._compiled_function_name(types.SimpleNamespace()) == "<unknown>"
    assert jax_backend._primitive_name(types.SimpleNamespace(name=None)) == "<unknown>"
    assert jax_backend._primitive_name(types.SimpleNamespace()) == "<unknown>"


def test_jax_wraps_are_idempotent(monkeypatch):
    jax_mod, compiled_type, primitive_type = install_jax_backend(monkeypatch)
    wrapped_call = compiled_type.__call__
    wrapped_pmap = jax_mod.pmap
    wrapped_shard_map = jax_mod.shard_map
    wrapped_bind = primitive_type.bind_with_trace
    jax_backend.JaxBackend().install()
    assert compiled_type.__call__ is wrapped_call
    assert jax_mod.pmap is wrapped_pmap
    assert jax_mod.shard_map is wrapped_shard_map
    assert primitive_type.bind_with_trace is wrapped_bind


def test_jax_inner_jit_skips_second_marker(monkeypatch):
    _jax_mod, compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)
    inner = compiled_type("matmul_relu")
    outer = compiled_type("train_step", body=lambda *args, **kwargs: inner())
    outer()
    assert [item["marker"] for item in pushes] == ["jax.jit.train_step"]


def test_jax_range_open_on_one_thread_does_not_skip_another(monkeypatch):
    _, compiled_type, _ = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)
    in_range = threading.Event()
    release = threading.Event()
    errors = []

    def blocking_body(*args, **kwargs):
        in_range.set()
        assert release.wait(timeout=5)

    def other_body(*args, **kwargs):
        return 1

    def run_blocking():
        try:
            compiled_type("thread_a", body=blocking_body)()
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=run_blocking)
    worker.start()
    assert in_range.wait(timeout=5)
    assert compiled_type("thread_b", body=other_body)() == 1
    release.set()
    worker.join(timeout=5)
    assert errors == []
    assert not worker.is_alive()
    assert [item["marker"] for item in pushes] == [
        "jax.jit.thread_a",
        "jax.jit.thread_b",
    ]


def test_jax_range_emits_marker_after_exception(monkeypatch):
    _jax_mod, compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    def failing_body(*args, **kwargs):
        raise ValueError("jit failed")

    with pytest.raises(ValueError, match="jit failed"):
        compiled_type("failing", body=failing_body)()

    def succeeding_body(*args, **kwargs):
        return 1

    assert compiled_type("succeeding", body=succeeding_body)() == 1
    assert [item["marker"] for item in pushes] == [
        "jax.jit.failing",
        "jax.jit.succeeding",
    ]


def test_jax_range_push_pop_balances_after_exception(monkeypatch):
    _jax_mod, compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    seen = []
    stack = []

    def push(marker, location, backend="", args="n/a"):
        seen.append(marker)
        stack.append(marker)

    monkeypatch.setattr(marker_ranges, "push_scope", push)
    monkeypatch.setattr(marker_ranges, "pop_scope", stack.pop)

    def failing_body(*args, **kwargs):
        raise ValueError("jit failed")

    with pytest.raises(ValueError, match="jit failed"):
        compiled_type("failing", body=failing_body)()

    def succeeding_body(*args, **kwargs):
        return 1

    assert compiled_type("succeeding", body=succeeding_body)() == 1
    assert seen == ["jax.jit.failing", "jax.jit.succeeding"]
    assert stack == []


def test_jax_primitive_emits_named_marker(monkeypatch):
    _jax_mod, _compiled_type, primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)
    primitive_type("dot_general").bind_with_trace(None, (), (), {})
    assert [item["marker"] for item in pushes] == ["jax.dot_general"]


def test_jax_primitive_bind_forwards_primitive_keyword(monkeypatch):
    _jax_mod, _compiled_type, primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)
    primitive = primitive_type("dot_general")
    primitive.bind_with_trace(primitive="payload")
    assert primitive.bind_kwargs == {"primitive": "payload"}
    assert [item["marker"] for item in pushes] == ["jax.dot_general"]


def test_jax_primitive_skips_when_range_open(monkeypatch):
    _jax_mod, compiled_type, primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)
    primitive = primitive_type("dot_general")
    compiled = compiled_type(
        "train_step",
        body=lambda *args, **kwargs: primitive.bind_with_trace(None, (), (), {}),
    )
    compiled()
    assert [item["marker"] for item in pushes] == ["jax.jit.train_step"]


def test_jax_pmap_call_emits_pmap_marker(monkeypatch):
    jax_mod, _compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    def pmap_passthrough(value):
        return value

    mapped = jax_mod.pmap(pmap_passthrough)
    assert mapped(1) == 1
    assert [item["marker"] for item in pushes] == ["jax.pmap.pmap_passthrough"]


def test_jax_pmap_method_binds_self(monkeypatch):
    jax_mod, _compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    class PmapMethodHost:
        @jax_mod.pmap
        def step(self, value):
            return value

    assert PmapMethodHost().step(1) == 1
    assert [item["marker"] for item in pushes] == ["jax.pmap.step"]


def test_jax_pmap_forwards_lower(monkeypatch):
    jax_mod, _compiled_type, _primitive_type = install_jax_backend(monkeypatch)

    def pmap_passthrough(value):
        return value

    assert jax_mod.pmap(pmap_passthrough).lower() == "lowered"


def test_jax_pmap_keyword_fun_emits_pmap_marker(monkeypatch):
    jax_mod, _compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    def pmap_square(value):
        return value * value

    mapped = jax_mod.pmap(fun=pmap_square)
    assert isinstance(mapped, jax_backend._RoctxMappedCallable)
    assert mapped(3) == pmap_square(3)
    assert [item["marker"] for item in pushes] == ["jax.pmap.pmap_square"]


def test_jax_pmap_factory_forwards_marker_prefix_and_original_keywords(monkeypatch):
    jax_mod, _compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    def pmap_passthrough(value):
        return value

    mapped = jax_mod.pmap(
        fun=pmap_passthrough, marker_prefix="user", original="user_original"
    )
    assert mapped.factory_kwargs == {
        "marker_prefix": "user",
        "original": "user_original",
    }
    assert mapped(1) == 1
    assert [item["marker"] for item in pushes] == ["jax.pmap.pmap_passthrough"]


def test_jax_shard_map_keyword_f_emits_shard_map_marker(monkeypatch):
    jax_mod, _compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    def shard_map_square(value):
        return value * value

    mapped = jax_mod.shard_map(f=shard_map_square, mesh=None)
    assert isinstance(mapped, jax_backend._RoctxMappedCallable)
    assert mapped(3) == shard_map_square(3)
    assert [item["marker"] for item in pushes] == ["jax.shard_map.shard_map_square"]


def test_jax_shard_map_decorator_factory_emits_shard_map_marker(monkeypatch):
    jax_mod, _compiled_type, _primitive_type = install_jax_backend(monkeypatch)
    pushes = record_scopes(monkeypatch)

    def shard_map_cube(value):
        return value * value * value

    mapped = jax_mod.shard_map(mesh=None)(shard_map_cube)
    assert isinstance(mapped, jax_backend._RoctxMappedCallable)
    assert mapped(3) == shard_map_cube(3)
    assert [item["marker"] for item in pushes] == ["jax.shard_map.shard_map_cube"]
