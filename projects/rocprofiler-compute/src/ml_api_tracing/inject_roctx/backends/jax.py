# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""ROCTX instrumentation backend for JAX.

Wraps jax.jit calls, the functions that jax.pmap and jax.shard_map return, and
eager primitive dispatch in ROCTX ranges. A JAX call made while a JAX range is
open on the same thread opens no second range.
"""

import threading
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

from ml_api_tracing.inject_roctx import marker_ranges
from utils.logger import console_log, console_warning

try:
    import jax
    from jax.extend.core import Primitive
    from jaxlib._jax import PjitFunction  # The type of every jax.jit result.
except ImportError:
    jax = Primitive = PjitFunction = None

_BACKEND_NAME = "jax"
# The active attribute is True while a JAX range is open on the thread.
_open_range = threading.local()


def install() -> None:
    """Wrap jax.jit calls, jax.pmap, jax.shard_map and primitive dispatch."""
    if jax is None:
        console_warning(
            "ml api trace", "Could not import JAX; skipping jax instrumentation."
        )
        return
    console_log("ml api trace", f"JAX version: {jax.__version__}")
    marker_ranges.add_framework_root(str(Path(jax.__file__).parent))
    PjitFunction.__call__ = _wrap_call(PjitFunction.__call__, "jax.jit", "__name__")
    Primitive.bind_with_trace = _wrap_call(Primitive.bind_with_trace, "jax", "name")
    jax.pmap = _wrap_transform(jax.pmap, "jax.pmap")
    jax.shard_map = _wrap_shard_map(jax.shard_map)
    console_log(
        "ml api trace",
        "Wrapped jax.jit calls, jax.pmap, jax.shard_map and primitive dispatch "
        "with ROCTX markers",
    )


def _wrap_call(
    call: Callable[..., Any], marker_prefix: str, name_attribute: str
) -> Callable[..., Any]:
    """Wrap call so that it runs in a ROCTX range.

    The range is named after an attribute of the first argument.
    """

    @wraps(call)
    def call_in_range(target: object, /, *args: Any, **kwargs: Any) -> object:
        marker = f"{marker_prefix}.{getattr(target, name_attribute, '<unknown>')}"
        return _run_in_range(marker, call, (target, *args), kwargs)

    return call_in_range


def _wrap_transform(
    transform: Callable[..., Any], marker_prefix: str
) -> Callable[..., Any]:
    """Wrap transform so that the function it returns runs in a ROCTX range."""

    @wraps(transform)
    def transform_in_range(*args: Any, **kwargs: Any) -> Callable[..., Any]:
        return _wrap_mapped(transform(*args, **kwargs), marker_prefix)

    return transform_in_range


def _wrap_shard_map(shard_map: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap shard_map so that the function it returns runs in a ROCTX range.

    Without its positional function, shard_map returns a decorator, which gets
    the same wrapper.
    """

    @wraps(shard_map)
    def shard_map_in_range(*args: Any, **kwargs: Any) -> Callable[..., Any]:
        if not args:
            return _wrap_transform(shard_map(**kwargs), "jax.shard_map")
        return _wrap_mapped(shard_map(*args, **kwargs), "jax.shard_map")

    return shard_map_in_range


def _wrap_mapped(mapped: Callable[..., Any], marker_prefix: str) -> Callable[..., Any]:
    """Wrap mapped so that it runs in a ROCTX range named after the user function."""
    marker = f"{marker_prefix}.{getattr(mapped, '__name__', '<unknown>')}"

    @wraps(mapped)
    def mapped_in_range(*args: Any, **kwargs: Any) -> object:
        return _run_in_range(marker, mapped, args, kwargs)

    return mapped_in_range


def _run_in_range(
    marker: str,
    call: Callable[..., Any],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> object:
    """Run call in a ROCTX range, unless a JAX range is open on this thread."""
    if getattr(_open_range, "active", False):
        return call(*args, **kwargs)
    location = marker_ranges.resolve_user_caller_location()
    marker_ranges.push_scope(marker, location, backend=_BACKEND_NAME)
    _open_range.active = True
    try:
        return call(*args, **kwargs)
    finally:
        _open_range.active = False
        marker_ranges.pop_scope()
