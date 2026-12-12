# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for the JAX backend wrappers."""

import threading
import types

import pytest

from ml_api_tracing.inject_roctx import marker_ranges
from ml_api_tracing.inject_roctx.backends import jax as jax_backend

FAKE_JAX_INIT = "/opt/fake/jax/__init__.py"


class FakePjitFunction:
    """Stand-in for jaxlib._jax.PjitFunction that calls body."""

    def __init__(self, name, body):
        self.__name__ = name
        self.body = body

    def __call__(self, *args, **kwargs):
        return self.body(*args, **kwargs)


class FakePrimitive:
    """Stand-in for jax.extend.core.Primitive."""

    def __init__(self, name):
        self.name = name

    def bind_with_trace(self, *args, **kwargs):
        return args, kwargs


class ScopeRecorder:
    """Stand in for push_scope and pop_scope."""

    def __init__(self):
        self.markers = []
        self.locations = []
        self.open_ranges = 0

    def push(self, marker, location, backend="", args="n/a"):
        self.markers.append((marker, backend))
        self.locations.append(location)
        self.open_ranges += 1

    def pop(self):
        self.open_ranges -= 1


class BlockingBody:
    """A jit body that holds its range open until the test releases it."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self):
        self.entered.set()
        assert self.release.wait(timeout=5)


def identity(value):
    return value


def square(value):
    return value * value


def lowered():
    return "lowered"


def fake_pmap(fun, *args, **kwargs):
    fun.lower = lowered
    return fun


def fake_shard_map(f=None, /, **kwargs):
    if f is None:
        return fake_shard_map
    return f


def raise_error():
    raise ValueError("jit failed")


@pytest.fixture
def scopes(monkeypatch):
    recorder = ScopeRecorder()
    monkeypatch.setattr(marker_ranges, "push_scope", recorder.push)
    monkeypatch.setattr(marker_ranges, "pop_scope", recorder.pop)
    return recorder


@pytest.fixture
def fake_jax(monkeypatch):
    """Install the backend over fake JAX entry points, restored after the test."""
    module = types.SimpleNamespace(
        __version__="0.11.0",
        __file__=FAKE_JAX_INIT,
        pmap=fake_pmap,
        shard_map=fake_shard_map,
    )
    roots = []
    monkeypatch.setattr(jax_backend, "jax", module)
    monkeypatch.setattr(jax_backend, "PjitFunction", FakePjitFunction)
    monkeypatch.setattr(jax_backend, "Primitive", FakePrimitive)
    monkeypatch.setattr(FakePjitFunction, "__call__", FakePjitFunction.__call__)
    monkeypatch.setattr(FakePrimitive, "bind_with_trace", FakePrimitive.bind_with_trace)
    monkeypatch.setattr(marker_ranges, "add_framework_root", roots.append)
    monkeypatch.setattr(jax_backend, "console_log", lambda *args: None)
    jax_backend.install()
    module.framework_roots = roots
    return module


def test_install_warns_when_jax_is_missing(monkeypatch):
    warnings = []
    monkeypatch.setattr(jax_backend, "jax", None)
    monkeypatch.setattr(
        jax_backend, "console_warning", lambda *args: warnings.append(args)
    )

    jax_backend.install()

    assert warnings == [
        ("ml api trace", "Could not import JAX; skipping jax instrumentation.")
    ]


def test_install_registers_the_jax_package_root(fake_jax):
    assert fake_jax.framework_roots == ["/opt/fake/jax"]


def test_jit_call_runs_in_range_with_caller_location(fake_jax, scopes):
    assert FakePjitFunction("train_step", identity)(1) == 1
    assert scopes.markers == [("jax.jit.train_step", "jax")]
    assert scopes.locations[0].startswith("test_jax.py:")


def test_jit_call_passes_a_keyword_named_target(fake_jax, scopes):
    assert FakePjitFunction("keyword_call", identity)(value=1) == 1
    assert FakePjitFunction("target_call", lambda target: target)(target=2) == 2


def test_jit_call_inside_a_jit_call_opens_no_range(fake_jax, scopes):
    inner = FakePjitFunction("matmul_relu", identity)
    outer = FakePjitFunction("train_step", lambda: inner(1))

    outer()

    assert scopes.markers == [("jax.jit.train_step", "jax")]


def test_primitive_bind_runs_in_range_named_after_the_primitive(fake_jax, scopes):
    assert FakePrimitive("dot_general").bind_with_trace(1, axis=0) == (
        (1,),
        {"axis": 0},
    )
    assert scopes.markers == [("jax.dot_general", "jax")]


def test_primitive_bind_inside_a_jit_call_opens_no_range(fake_jax, scopes):
    primitive = FakePrimitive("dot_general")
    FakePjitFunction("train_step", lambda: primitive.bind_with_trace())()

    assert scopes.markers == [("jax.jit.train_step", "jax")]


def test_range_on_one_thread_does_not_skip_another_thread(fake_jax, scopes):
    body = BlockingBody()
    worker = threading.Thread(target=FakePjitFunction("thread_a", body))
    worker.start()
    assert body.entered.wait(timeout=5)

    FakePjitFunction("thread_b", identity)(1)
    body.release.set()
    worker.join(timeout=5)

    assert scopes.markers == [("jax.jit.thread_a", "jax"), ("jax.jit.thread_b", "jax")]


def test_range_closes_when_the_call_raises(fake_jax, scopes):
    with pytest.raises(ValueError, match="jit failed"):
        FakePjitFunction("failing", raise_error)()
    FakePjitFunction("succeeding", identity)(1)

    assert scopes.markers == [("jax.jit.failing", "jax"), ("jax.jit.succeeding", "jax")]
    assert scopes.open_ranges == 0


def test_pmap_result_runs_in_range_named_after_the_user_function(fake_jax, scopes):
    assert fake_jax.pmap(square)(3) == 9
    assert scopes.markers == [("jax.pmap.square", "jax")]


def test_pmap_result_keeps_its_attributes(fake_jax):
    assert fake_jax.pmap(square).lower() == "lowered"


def test_shard_map_result_runs_in_range(fake_jax, scopes):
    assert fake_jax.shard_map(square, mesh=None)(3) == 9
    assert scopes.markers == [("jax.shard_map.square", "jax")]


def test_shard_map_decorator_result_runs_in_range(fake_jax, scopes):
    assert fake_jax.shard_map(mesh=None)(square)(3) == 9
    assert scopes.markers == [("jax.shard_map.square", "jax")]
