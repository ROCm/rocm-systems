# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``NCCLConfig.nvls_host_mode`` (``ncclConfig_t::nvlsHostMode``, NCCL 2.32.3).

NVLS never activates on AMD, but the field is public and a Python caller can
set it, so it has to reach ``ncclConfig_t`` unchanged. ``NCCLConfig`` is a
facade: a field whose name matches no writable member of the low-level struct
is treated as Python-only and silently dropped, and ``None`` is skipped. So a
missing or renamed binding would not raise, and the library would keep running
with its default. Each case below checks the low-level struct the facade
materializes into.

No GPU or librccl is needed: nothing here calls the library. The
``test/nccl4py`` build-smoke harness runs it from ``CPU_SMOKE_TESTS``.
"""


def _nvls_host_mode(**fields):
    """The ``nvls_host_mode`` an ``NCCLConfig`` built from ``fields`` passes down."""
    import nccl.core as nccl

    return nccl.NCCLConfig(**fields)._to_lowpp().nvls_host_mode


def test_nvls_host_mode_is_exported():
    import nccl.core as nccl
    from nccl.core.typing import NcclNvlsHostMode

    assert "NcclNvlsHostMode" in nccl.__all__
    assert nccl.NcclNvlsHostMode is NcclNvlsHostMode


def test_unset_nvls_host_mode_keeps_the_library_default():
    from nccl.bindings import nccl as lowpp

    # NCCL_CONFIG_UNDEF_INT, which ncclNvlsHostModeDefault shares.
    assert _nvls_host_mode() == lowpp.NvlsHostMode.Default == -2147483648


def test_nvls_host_mode_members_match_the_c_enum():
    import nccl.core as nccl
    from nccl.bindings import nccl as lowpp

    mode = nccl.NcclNvlsHostMode
    assert mode.ENABLE == lowpp.NvlsHostMode.Enable == 0
    assert mode.DISABLE_TRANSPORT == lowpp.NvlsHostMode.DisableTransport == 1
    assert mode.DISABLE_SYMMETRIC_MULTIMEM == lowpp.NvlsHostMode.DisableSymmetricMultimem == 2
    assert mode.DISABLE == lowpp.NvlsHostMode.Disable == 2147483647


def test_nvls_host_mode_reaches_lowpp():
    import nccl.core as nccl

    mode = nccl.NcclNvlsHostMode
    # ENABLE is 0, a falsy value, but only None is skipped, so it must still be passed down.
    assert _nvls_host_mode(nvls_host_mode=mode.ENABLE) == 0
    assert _nvls_host_mode(nvls_host_mode=mode.DISABLE_TRANSPORT) == 1
    assert _nvls_host_mode(nvls_host_mode=mode.DISABLE_SYMMETRIC_MULTIMEM) == 2
    # The two DISABLE_ components are flags and combine with |.
    both = mode.DISABLE_TRANSPORT | mode.DISABLE_SYMMETRIC_MULTIMEM
    assert _nvls_host_mode(nvls_host_mode=both) == 3
    assert _nvls_host_mode(nvls_host_mode=mode.DISABLE) == 2147483647


def test_nvls_host_mode_does_not_disturb_the_neighbouring_config_fields():
    import nccl.core as nccl

    # nvlsHostMode is the last ncclConfig_t member after hostCftMode; a layout slip would swap them.
    cfg = nccl.NCCLConfig(
        host_cft_mode=nccl.NcclHostCftMode.DISABLE,
        nvls_host_mode=nccl.NcclNvlsHostMode.DISABLE_TRANSPORT,
    )._to_lowpp()
    assert (cfg.host_cft_mode, cfg.nvls_host_mode) == (2, 1)
