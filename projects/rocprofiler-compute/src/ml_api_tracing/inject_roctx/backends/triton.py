# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""ROCTX instrumentation backend for Triton.

Wraps JITFunction.run and CompiledKernel.run so @triton.jit launches
appear as ROCTX markers. Inductor fused kernels that use PyTorch's static
launcher are not wrapped.
"""

import importlib.util
import inspect
import types
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from ml_api_tracing.inject_roctx import marker_ranges
from ml_api_tracing.inject_roctx.backend_contract import register
from ml_api_tracing.marker_format import format_args_blob, render_dtype_shape
from utils.logger import console_log, console_warning

_BACKEND_NAME = "triton"
_JIT_MARKER_PREFIX = "triton.JITFunction"
_COMPILED_MARKER_PREFIX = "triton.CompiledKernel"
# CompiledKernel.run receives the grid, the stream, the function, its metadata
# and the launch hooks before the kernel arguments.
_LAUNCHER_VALUE_COUNT = 9
_LaunchArgs = Callable[[object, Tuple[Any, ...], Dict[str, Any]], str]


def patch_triton_launcher() -> None:
    """Wrap every available Triton launch entry point."""
    wrapped_any = False
    jit_function = _CoreState.jit_function
    compiled_kernel = _CoreState.compiled_kernel
    if jit_function is not None:
        wrapped_any |= _wrap_launch(jit_function, _JIT_MARKER_PREFIX, _jit_launch_args)
    if compiled_kernel is not None:
        wrapped_any |= _wrap_launch(
            compiled_kernel, _COMPILED_MARKER_PREFIX, _compiled_launch_args
        )
    if not wrapped_any:
        console_warning(
            "ml api trace",
            "No Triton launch entry points found to instrument; "
            "Triton API tracing may have no effect.",
        )


def _resolve_triton() -> bool:
    """Bind the triton handles on _CoreState. Returns True if triton is importable."""
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        from triton.compiler import CompiledKernel as _CK

        _CoreState.compiled_kernel = _CK
    except Exception:
        _CoreState.compiled_kernel = None
    try:
        from triton.runtime.jit import JITFunction as _JIT

        _CoreState.jit_function = _JIT
    except Exception:
        _CoreState.jit_function = None
    return _CoreState.compiled_kernel is not None or _CoreState.jit_function is not None


def _register_framework_root() -> None:
    """Register triton's package directory as a framework root for
    caller-location resolution."""
    try:
        import triton

        console_log(
            "ml api trace",
            f"Triton version: {getattr(triton, '__version__', '<unknown>')}",
        )
        triton_file = getattr(triton, "__file__", None)
        if triton_file:
            marker_ranges.add_framework_root(str(Path(triton_file).parent))
    except Exception as exc:
        console_warning(
            "ml api trace",
            f"Could not register triton framework root: {exc}",
        )


def _extract_kernel_name(obj: object, default: str = "<triton_kernel>") -> str:
    """Resolve the kernel name from name, metadata, or fn,
    returning default when none is available."""
    name = getattr(obj, "name", None)
    if isinstance(name, str) and name:
        return name

    metadata = getattr(obj, "metadata", None)
    if isinstance(metadata, dict):
        meta_name = metadata.get("name")
        if isinstance(meta_name, str) and meta_name:
            return meta_name
    else:
        meta_name = getattr(metadata, "name", None)
        if isinstance(meta_name, str) and meta_name:
            return meta_name

    fn = getattr(obj, "fn", None)
    fn_name = getattr(fn, "__name__", None)
    if isinstance(fn_name, str) and fn_name:
        return fn_name

    return default


def _jit_launch_args(
    kernel: object, call_args: Tuple[Any, ...], call_kwargs: Dict[str, Any]
) -> str:
    """Bind a JITFunction launch to the kernel signature, defaults included."""
    signature = kernel.signature
    kernel_kwargs = {
        name: value
        for name, value in call_kwargs.items()
        if name in signature.parameters
    }
    bound = signature.bind_partial(*call_args, **kernel_kwargs)
    bound.apply_defaults()
    return _format_named_args(bound.arguments)


def _compiled_launch_args(
    kernel: object, call_args: Tuple[Any, ...], call_kwargs: Dict[str, Any]
) -> str:
    """Pair the kernel parameters with the values after the launcher values."""
    parameter_names = kernel.src.fn.signature.parameters
    kernel_values = call_args[_LAUNCHER_VALUE_COUNT:]
    return _format_named_args(dict(zip(parameter_names, kernel_values)))


def _format_named_args(arguments: Mapping[str, Any]) -> str:
    """Render each readable argument as name=value."""
    parts = []
    for name, value in arguments.items():
        rendered = _render_argument(value)
        if rendered is None:
            continue
        parts.append(f"{name}={rendered}")
    return format_args_blob(parts)


def _render_argument(value: object) -> Optional[str]:
    """Return dtype[shape] for a tensor, or the repr of a scalar or constexpr."""
    rendered = render_dtype_shape(value)
    if rendered is not None:
        return rendered
    constexpr_value = getattr(value, "value", value)
    if isinstance(constexpr_value, (int, float, bool, str)):
        return repr(constexpr_value)
    return None


def _run_with_marker(
    kernel: object,
    marker_prefix: str,
    launch_args: _LaunchArgs,
    launch: Callable[..., Any],
    call_args: Tuple[Any, ...],
    call_kwargs: Dict[str, Any],
) -> object:
    """Run launch(*call_args, **call_kwargs) inside a ROCTX range."""
    marker = f"{marker_prefix}.{_extract_kernel_name(kernel)}"
    location = marker_ranges.resolve_user_caller_location()
    try:
        args = launch_args(kernel, call_args, call_kwargs)
    except Exception:
        args = "n/a"
    marker_ranges.push_scope(marker, location, backend=_BACKEND_NAME, args=args)
    try:
        return launch(*call_args, **call_kwargs)
    finally:
        marker_ranges.pop_scope()


def _wrap_run_method(
    run: Callable[..., Any], marker_prefix: str, launch_args: _LaunchArgs
) -> Callable[..., Any]:
    """Return a run method that launches inside a ROCTX range."""

    @wraps(run)
    def run_in_range(kernel: object, /, *args: Any, **kwargs: Any) -> object:
        bound_run = types.MethodType(run, kernel)
        return _run_with_marker(
            kernel, marker_prefix, launch_args, bound_run, args, kwargs
        )

    run_in_range._roctx_wrapped = True
    return run_in_range


def _wrap_run_property(
    run: property, marker_prefix: str, launch_args: _LaunchArgs
) -> property:
    """Return a run property whose launcher launches inside a ROCTX range."""
    get_launcher = run.fget

    @wraps(get_launcher)
    def get_launcher_in_range(kernel: object) -> Callable[..., Any]:
        launcher = get_launcher(kernel)

        def launch_in_range(*args: Any, **kwargs: Any) -> object:
            return _run_with_marker(
                kernel, marker_prefix, launch_args, launcher, args, kwargs
            )

        return launch_in_range

    get_launcher_in_range._roctx_wrapped = True
    return property(get_launcher_in_range, run.fset, run.fdel)


def _wrap_launch(owner: type, marker_prefix: str, launch_args: _LaunchArgs) -> bool:
    """Wrap owner.run, a method or a property, with a ROCTX range.

    Idempotent. Returns True when the wrapper is installed or already present.
    """
    run = inspect.getattr_static(owner, "run", None)
    if run is None:
        return False
    wrapped_target = run.fget if isinstance(run, property) else run
    if getattr(wrapped_target, "_roctx_wrapped", False):
        return True

    try:
        if isinstance(run, property):
            wrapped_run = _wrap_run_property(run, marker_prefix, launch_args)
        else:
            wrapped_run = _wrap_run_method(run, marker_prefix, launch_args)
        setattr(owner, "run", wrapped_run)
    except Exception as exc:
        console_warning(
            "ml api trace",
            f"Could not patch {owner.__name__}.run: {exc}",
        )
        return False

    console_log(
        "ml api trace",
        f"Wrapped {owner.__name__}.run with ROCTX markers",
    )
    return True


class _TritonState:
    """Resolved Triton launch entry-point handles, populated by _resolve_triton()."""

    def __init__(self) -> None:
        self.compiled_kernel: Any = None
        self.jit_function: Any = None


_CoreState = _TritonState()


class TritonBackend:
    name = "triton"

    def install(self) -> None:
        if not _resolve_triton():
            console_warning(
                "ml api trace",
                "Triton is not installed; skipping triton instrumentation.",
            )
            return
        if not marker_ranges.ensure_python_tier():
            console_warning(
                "ml api trace",
                "ROCTX bindings not found; skipping triton instrumentation.",
            )
            return
        _register_framework_root()
        patch_triton_launcher()


register(TritonBackend())
