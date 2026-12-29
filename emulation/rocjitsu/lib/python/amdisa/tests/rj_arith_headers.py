# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Public rj-arith declarations and exact symbol routing helpers for tests."""

from pathlib import Path
import re


def public_headers() -> str:
    directory = Path(__file__).resolve().parents[3] / 'arith/include/rj_arith/detail'
    return '\n'.join(
        path.read_text() for path in sorted(directory.glob('rj_arith_*.h'))
    )


def routes_symbol(text: str, symbol: str) -> bool:
    """Return whether ``text`` references ``symbol`` as a complete identifier."""
    return bool(re.search(rf'\b{re.escape(symbol)}\b', text))


def assert_routes_symbol(text: str, symbol: str, msg: str = '') -> None:
    """Assert that ``text`` references ``symbol`` as a complete identifier."""
    if routes_symbol(text, symbol):
        return
    routed = sorted(set(re.findall(r'rj_internal_arith_\w+', text)))
    detail = f'{symbol} not routed; body routes {routed}'
    if msg:
        detail = f'{msg}: {detail}'
    raise AssertionError(detail)


def assert_not_routes_symbol(text: str, symbol: str, msg: str = '') -> None:
    """Assert that ``text`` does not reference ``symbol`` as a complete identifier."""
    if not routes_symbol(text, symbol):
        return
    routed = sorted(set(re.findall(r'rj_internal_arith_\w+', text)))
    detail = f'{symbol} unexpectedly routed; body routes {routed}'
    if msg:
        detail = f'{msg}: {detail}'
    raise AssertionError(detail)


def assert_routes_to(
    text: str,
    func: str,
    suffix: str = '',
    waves: tuple[str, ...] = ('_w32', '_w64'),
) -> None:
    """Assert wave entry points for ``func``, matching complete identifiers.

    A plain substring check lets a longer suffix satisfy a shorter expectation, so
    `_w64_gfx12` silently passes when the generator emits `_w64_gfx1250`, and `_w64`
    silently passes when the generator emits `_w64_gfx942` or `_w64_gfx10`.
    """
    for wave in waves:
        assert_routes_symbol(text, func + wave + suffix)
