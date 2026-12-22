# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nccl.core.set_encryption`` configures RCCL's socket encryption (NCCL 2.32.6).

The public ``nccl.core`` API (``NCCLEncryptionConfig``, ``NcclEncryptionMode``,
``set_encryption``) materializes an ``ncclEncryptionConfig_t`` and passes it to
``ncclSetEncryption`` in ``librccl.so``. RCCL validates the config there: a PSK
shorter than 32 bytes, or PSK mode without a key, is ``ncclInvalidArgument``, so
those errors prove the facade's fields reached the library. No GPU is needed::

    NCCL_LIBRARY=<build>/librccl.so pytest tests/test_encryption.py

Imports stay inside the tests so the low-level control still runs where
``nccl.core`` has no encryption API.
"""

import sys
import types

import pytest

@pytest.fixture(autouse=True)
def _isolated_hip_import():
    try:
        __import__("hip")
    except ModuleNotFoundError as error:
        if error.name not in ("hip", "hip.hip"):
            raise
    else:
        yield
        return

    def relevant(name):
        return name.split(".", 1)[0] in ("hip", "cuda", "nccl")

    saved = {name: module for name, module in sys.modules.copy().items() if relevant(name)}
    for name in saved:
        del sys.modules[name]
    hip_stub = types.ModuleType("hip")
    hip_stub.hip = types.ModuleType("hip.hip")
    sys.modules.update({"hip": hip_stub, "hip.hip": hip_stub.hip})
    try:
        yield
    finally:
        for name in list(sys.modules):
            if relevant(name):
                del sys.modules[name]
        sys.modules.update(saved)

_PSK = "k" * 32  # ncclPskMinBytes


def _assert_invalid_argument(call):
    import nccl.bindings as b

    with pytest.raises(b.NCCLError) as exc:
        call()
    assert exc.value.status == b.Result.InvalidArgument


def test_bindings_set_encryption_reaches_rccl():
    """Control: the low-level binding reaches ncclSetEncryption."""
    import nccl.bindings as b

    cfg = b.EncryptionConfig()
    cfg.mode = b.EncryptionMode.PSK
    cfg.psk = "short"
    try:
        _assert_invalid_argument(lambda: b.set_encryption(cfg))
        cfg.psk = _PSK
        b.set_encryption(cfg)
    finally:
        b.set_encryption(0)


def test_core_set_encryption():
    import nccl.bindings as b
    import nccl.core as nccl
    from nccl.core import NCCLEncryptionConfig, NcclEncryptionMode, set_encryption

    for name in ("NCCLEncryptionConfig", "NcclEncryptionMode", "set_encryption"):
        assert name in nccl.__all__, name
    assert int(NcclEncryptionMode.NONE) == int(b.EncryptionMode.NONE)
    assert int(NcclEncryptionMode.PSK) == int(b.EncryptionMode.PSK)

    cfg = NCCLEncryptionConfig(mode=NcclEncryptionMode.PSK, psk=_PSK)
    lowpp = cfg._to_lowpp()
    assert lowpp.mode == NcclEncryptionMode.PSK
    assert lowpp.psk == _PSK

    try:
        assert set_encryption(cfg) is None
        _assert_invalid_argument(
            lambda: set_encryption(NCCLEncryptionConfig(mode=NcclEncryptionMode.PSK, psk="short"))
        )
        _assert_invalid_argument(
            lambda: set_encryption(NCCLEncryptionConfig(mode=NcclEncryptionMode.PSK))
        )
        set_encryption(NCCLEncryptionConfig())
    finally:
        set_encryption()


def test_core_clear_encryption_forwards_null(monkeypatch):
    from nccl.core import encryption

    calls = []
    monkeypatch.setattr(encryption._nccl_bindings, "set_encryption", calls.append)
    assert encryption.set_encryption(None) is None
    assert calls == [0]
    calls.clear()
    assert encryption.set_encryption() is None
    assert calls == [0]
