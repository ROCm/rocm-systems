"""Tests for CCOB parser module."""

import struct
import subprocess
from pathlib import Path

import pytest

from bundle_test_utils import make_ccob, make_uncompressed_bundle
from rocm_kpack.ccob_parser import (
    CCOBHeader,
    UncompressedBundle,
    decompress_ccob,
    extract_all_code_objects,
    extract_code_objects_from_fatbin,
    list_ccob_targets,
    parse_ccob_file,
    parse_concatenated_bundles,
    parse_fatbin_data,
)
from rocm_kpack.coff import SECTION_HIP_FATBIN, CoffSurgery
from rocm_kpack.elf import ElfSurgery


def test_ccob_header_parse():
    """Test CCOB header parsing."""
    # Construct a minimal CCOB v3 header
    header = (
        b"CCOB"  # Magic
        b"\x03\x00\x01\x00"  # Version 3, compression method 1 (zstd)
        b"\x0c\x8b\x12\x00\x00\x00\x00\x00"  # totalSize: 1,215,244
        b"\x38\x7f\xc6\x00\x00\x00\x00\x00"  # uncompressedSize: 13,008,696
        b"\xde\x30\xdc\xec\xea\x03\x74\xc3"  # hash
    )

    parsed = CCOBHeader.parse(header)
    assert parsed.magic == "CCOB"
    assert parsed.version == 3
    assert parsed.compression_method == 1
    assert parsed.total_size == 1_215_244
    assert parsed.uncompressed_size == 13_008_696


def test_ccob_header_invalid_magic():
    """Test that invalid magic raises ValueError."""
    bad_header = b"XXXX" + b"\x00" * 28

    with pytest.raises(ValueError, match="Invalid magic"):
        CCOBHeader.parse(bad_header)


def test_ccob_header_too_short():
    """Test that short header raises ValueError."""
    short_header = b"CCOB" + b"\x00" * 20

    with pytest.raises(ValueError, match="Header too short"):
        CCOBHeader.parse(short_header)


def test_decompress_ccob_with_real_binary(tmp_path: Path, toolchain):
    """Test CCOB decompression with a real ROCm binary."""
    # Find a real ROCm library with CCOB bundle
    rocm_lib = Path("/home/stella/workspace/rocm/gfx1100/lib/librocblas.so.5")

    if not rocm_lib.exists():
        pytest.skip("librocblas.so.5 not found")

    # Extract .hip_fatbin section
    fatbin_path = tmp_path / "librocblas_fatbin.o"
    result = subprocess.run(
        ["objcopy", "--dump-section", f".hip_fatbin={fatbin_path}", str(rocm_lib)],
        capture_output=True,
    )

    if result.returncode != 0:
        pytest.skip("Could not extract .hip_fatbin section")

    # Parse and decompress
    bundle = parse_ccob_file(fatbin_path)

    # Verify structure
    assert bundle.magic.startswith("__CLANG_OFFLOAD_BUNDLE__")
    assert bundle.num_entries > 0

    # Should have at least one device target
    triples = bundle.list_triples()
    device_targets = [t for t in triples if "hipv4-amdgcn" in t]
    assert len(device_targets) > 0

    # Verify we can extract code objects
    for triple in device_targets:
        code_obj = bundle.get_code_object(triple)
        assert code_obj is not None
        assert len(code_obj) > 0


def test_list_ccob_targets_with_real_binary(tmp_path: Path):
    """Test listing CCOB targets."""
    rocm_lib = Path("/home/stella/workspace/rocm/gfx1100/lib/librocblas.so.5")

    if not rocm_lib.exists():
        pytest.skip("librocblas.so.5 not found")

    # Extract .hip_fatbin section
    fatbin_path = tmp_path / "librocblas_fatbin.o"
    result = subprocess.run(
        ["objcopy", "--dump-section", f".hip_fatbin={fatbin_path}", str(rocm_lib)],
        capture_output=True,
    )

    if result.returncode != 0:
        pytest.skip("Could not extract .hip_fatbin section")

    # List targets
    data = fatbin_path.read_bytes()
    targets = list_ccob_targets(data)

    # Should have host + device targets
    assert len(targets) > 0
    assert any("host-" in t for t in targets)
    assert any("hipv4-amdgcn" in t for t in targets)


def test_decompress_respects_total_size():
    """Test that decompression respects totalSize field, not buffer size.

    This is the key fix that clang-offload-bundler is missing.
    """
    # This test would need a crafted CCOB with padding, which we have
    # in librocblas.so.5. The test above verifies this works.
    pass


def test_uncompressed_bundle_get_code_object():
    """Test getting specific code object from bundle."""
    # Create a minimal uncompressed bundle structure
    magic = b"__CLANG_OFFLOAD_BUNDLE__\x00"[:24]
    num_entries = (1).to_bytes(8, "little")

    # Single entry: offset=100, size=10, triple="test-triple"
    triple = b"test-triple"
    entry = (
        (100).to_bytes(8, "little")  # offset
        + (10).to_bytes(8, "little")  # size
        + len(triple).to_bytes(8, "little")  # triple_size
        + triple
    )

    # Padding to offset 100, then code object data
    padding = b"\x00" * (100 - 32 - len(entry))
    code_data = b"0123456789"

    bundle_data = magic + num_entries + entry + padding + code_data

    # Parse
    bundle = UncompressedBundle.parse(bundle_data)

    assert bundle.num_entries == 1
    assert bundle.entries[0].triple == "test-triple"

    # Get code object
    code_obj = bundle.get_code_object("test-triple")
    assert code_obj == b"0123456789"

    # Try non-existent triple
    assert bundle.get_code_object("nonexistent") is None


# ---------------------------------------------------------------------------
# Multi-CCOB tests
# ---------------------------------------------------------------------------


def test_parse_fatbin_data_single_ccob():
    """Single CCOB round-trips correctly."""
    bundle_bytes = make_uncompressed_bundle(
        [
            ("host-x86_64-unknown-linux-gnu-", b""),
            ("hipv4-amdgcn-amd-amdhsa--gfx942", b"CODE_OBJ_A"),
        ]
    )
    ccob = make_ccob(bundle_bytes)

    bundles = parse_fatbin_data(ccob)
    assert len(bundles) == 1
    assert bundles[0].num_entries == 2


def test_parse_fatbin_data_multiple_ccobs():
    """Multiple back-to-back CCOBs are all extracted.

    Matches the layout produced by the linker for multi-TU HIP binaries.
    Verifies the fix for the bug where only the first CCOB was parsed.
    See: llvm/lib/Object/OffloadBundle.cpp:33-99 (extractOffloadBundle)
    """
    bundle_a = make_uncompressed_bundle(
        [
            ("host-x86_64-unknown-linux-gnu-", b""),
            ("hipv4-amdgcn-amd-amdhsa--gfx942", b"KERNEL_A"),
        ]
    )
    bundle_b = make_uncompressed_bundle(
        [
            ("host-x86_64-unknown-linux-gnu-", b""),
            ("hipv4-amdgcn-amd-amdhsa--gfx942", b"KERNEL_B"),
        ]
    )
    bundle_c = make_uncompressed_bundle(
        [
            ("host-x86_64-unknown-linux-gnu-", b""),
            ("hipv4-amdgcn-amd-amdhsa--gfx942", b"KERNEL_C"),
        ]
    )

    fatbin = make_ccob(bundle_a) + make_ccob(bundle_b) + make_ccob(bundle_c)

    bundles = parse_fatbin_data(fatbin)
    assert len(bundles) == 3

    # Verify we can extract each code object
    objs = extract_code_objects_from_fatbin(fatbin)
    assert len(objs) == 3
    assert objs[0].data == b"KERNEL_A"
    assert objs[1].data == b"KERNEL_B"
    assert objs[2].data == b"KERNEL_C"


def test_parse_fatbin_data_ccobs_with_padding():
    """CCOBs separated by page-alignment padding (zeros).

    Real linker output page-aligns each CCOB. The parser must skip padding
    bytes between entries, matching LLVM's magic-scanning approach.
    """
    ccob_a = make_ccob(
        make_uncompressed_bundle([("hipv4-amdgcn-amd-amdhsa--gfx942", b"A" * 100)])
    )
    ccob_b = make_ccob(
        make_uncompressed_bundle([("hipv4-amdgcn-amd-amdhsa--gfx942", b"B" * 100)])
    )

    # Pad first CCOB to next 4096-byte boundary
    padded_size = ((len(ccob_a) + 4095) // 4096) * 4096
    padding = b"\x00" * (padded_size - len(ccob_a))
    fatbin = ccob_a + padding + ccob_b

    objs = extract_code_objects_from_fatbin(fatbin)
    assert len(objs) == 2
    assert objs[0].data == b"A" * 100
    assert objs[1].data == b"B" * 100


def test_parse_fatbin_data_empty_raises():
    """Empty or unrecognized data raises ValueError."""
    with pytest.raises(ValueError, match="Unrecognized fatbin format"):
        parse_fatbin_data(b"")

    with pytest.raises(ValueError, match="Unrecognized fatbin format"):
        parse_fatbin_data(b"\x00" * 100)


@pytest.mark.parametrize(
    "payload",
    [
        b"prefixCCOB" + struct.pack("<HHIIQ", 2, 1, 3024224256, 0, 0) + bytes(40),
        b"prefix" + make_uncompressed_bundle([("nested", b"not another bundle")]),
    ],
    ids=["ccob-magic", "nested-bundle"],
)
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("compressed_following", [False, True])
def test_payload_magic_is_not_a_bundle_boundary(
    payload, compressed, compressed_following
):
    """Payload magic must neither truncate code objects nor create extra bundles."""
    first = make_uncompressed_bundle([("hipv4-amdgcn-amd-amdhsa--gfx950", payload)])
    following = make_uncompressed_bundle(
        [("hipv4-amdgcn-amd-amdhsa--gfx950", b"following kernel")]
    )
    if compressed:
        first = make_ccob(first)
    if compressed_following:
        following = make_ccob(following)
    fatbin = bytes(16) + first + bytes(64) + following + bytes(16)

    objects = extract_code_objects_from_fatbin(fatbin)

    assert [obj.data for obj in objects] == [payload, b"following kernel"]
    assert [obj.bundle_index for obj in objects] == [0, 1]


def test_parse_ccob_file_keeps_every_bundle_in_the_envelope(tmp_path: Path):
    """The public file entry point must hand back the whole decompressed buffer.

    `parse_ccob_file()` returns one UncompressedBundle, but callers go on to
    run extract_all_code_objects() over its `.data` to reach every bundle in
    the envelope. Enumeration trims `.data` to a single bundle's extent, so
    routing the public path through that trim silently reduced this chain to
    the first bundle only. Pin the whole chain, payloads and indices both.
    """
    payloads = {
        "gfx900": b"first kernel payload",
        "gfx1030": b"second kernel payload",
        "gfx1100": b"third kernel payload",
    }
    envelope = tmp_path / "three_bundles.ccob"
    envelope.write_bytes(
        make_ccob(
            b"".join(
                make_uncompressed_bundle(
                    [
                        ("host-x86_64-unknown-linux-gnu", b""),
                        (f"hipv4-amdgcn-amd-amdhsa--{arch}", payload),
                    ]
                )
                for arch, payload in payloads.items()
            )
        )
    )

    objects = extract_all_code_objects(parse_ccob_file(envelope).data)

    assert [obj.target for obj in objects] == [
        f"hipv4-amdgcn-amd-amdhsa--{arch}" for arch in payloads
    ]
    assert [obj.data for obj in objects] == list(payloads.values())
    assert [obj.bundle_index for obj in objects] == [0, 1, 2]


def test_concatenated_bundles_ignore_nested_bundle():
    """The uncompressed-only entry point also skips complete payloads."""
    payload = make_uncompressed_bundle([("nested", b"nested payload")])
    first = make_uncompressed_bundle([("first", payload)])
    following = make_uncompressed_bundle([("following", b"next payload")])

    bundles = parse_concatenated_bundles(first + bytes(16) + following)

    assert len(bundles) == 2
    assert bundles[0].get_code_object("first") == payload
    assert bundles[1].get_code_object("following") == b"next payload"


@pytest.mark.parametrize(
    "parse", [UncompressedBundle.parse, parse_concatenated_bundles, parse_fatbin_data]
)
@pytest.mark.parametrize("invalid_offset", [0, (1 << 64) - 1])
def test_uncompressed_bundle_rejects_invalid_entry_range(parse, invalid_offset):
    """Reject payloads that overlap descriptors or extend beyond the input."""
    bundle = bytearray(make_uncompressed_bundle([("target", b"payload")]))
    struct.pack_into("<Q", bundle, 32, invalid_offset)

    with pytest.raises(ValueError, match="Entry 0"):
        parse(bytes(bundle))


@pytest.mark.parametrize("parse", [parse_concatenated_bundles, parse_fatbin_data])
def test_uncompressed_bundle_rejects_truncated_payload(parse):
    bundle = make_uncompressed_bundle([("target", b"payload")])

    with pytest.raises(ValueError, match="Entry 0"):
        parse(bundle[:-1])


def _truncate_payload(bundle: bytes) -> bytes:
    return bundle[:-1]


def _overlap_descriptors(bundle: bytes) -> bytes:
    corrupted = bytearray(bundle)
    struct.pack_into("<Q", corrupted, 32, 0)
    return bytes(corrupted)


@pytest.mark.parametrize("parse", [parse_fatbin_data, extract_code_objects_from_fatbin])
@pytest.mark.parametrize(
    "corrupt, match",
    [
        (_truncate_payload, "Entry 0 payload truncated"),
        (_overlap_descriptors, "Entry 0 payload overlaps"),
    ],
    ids=["truncated-payload", "descriptor-overlap"],
)
def test_malformed_bundle_after_valid_one_in_ccob_raises(parse, corrupt, match):
    """A bad bundle behind a good one in one envelope must not be skipped.

    Enumeration used to swallow ValueError and continue, so a malformed
    trailing bundle silently vanished and the caller got a short, plausible
    result instead of an error. Put the damage after a bundle that parses
    cleanly, so reaching it requires the walk to have advanced correctly.
    """
    good = make_uncompressed_bundle([("hipv4-amdgcn-amd-amdhsa--gfx1100", b"good")])
    bad = corrupt(
        make_uncompressed_bundle([("hipv4-amdgcn-amd-amdhsa--gfx1030", b"bad!")])
    )

    assert len(parse(make_ccob(good))) == 1, "the good bundle alone must parse"

    with pytest.raises(ValueError, match=match):
        parse(make_ccob(good + bad))


def test_uncompressed_boundary_uses_all_entries():
    """Descriptor order need not match payload order; empty host entries are valid."""
    bundle = bytearray(
        make_uncompressed_bundle([("first", b"first payload"), ("host", b"")])
    )
    first_offset = struct.unpack_from("<Q", bundle, 32)[0]
    struct.pack_into("<Q", bundle, 32 + 24 + len("first"), first_offset)
    following = make_uncompressed_bundle([("next", b"next payload")])

    bundles = parse_fatbin_data(bytes(bundle) + following)

    assert len(bundles) == 2
    assert bundles[0].get_code_object("first") == b"first payload"
    assert bundles[0].get_code_object("host") == b""
    assert bundles[1].get_code_object("next") == b"next payload"


def test_empty_uncompressed_bundle_makes_progress():
    empty = make_uncompressed_bundle([])
    following = make_uncompressed_bundle([("next", b"payload")])

    bundles = parse_fatbin_data(empty + bytes(16) + following)

    assert len(bundles) == 2
    assert bundles[0].num_entries == 0
    assert bundles[1].get_code_object("next") == b"payload"


def test_parse_fatbin_data_real_elf_binary(test_assets_dir):
    """Parses the .hip_fatbin section of a real, compiled ELF binary."""
    binary = test_assets_dir / "bundled_binaries/linux/cov5/libtest_kernel_single.so"
    if not binary.exists():
        pytest.skip(f"test asset not found: {binary}")

    data = ElfSurgery.read_section(binary, ".hip_fatbin")
    assert data is not None

    bundles = parse_fatbin_data(data)
    assert len(bundles) == 1

    code_objects = extract_code_objects_from_fatbin(data)
    assert len(code_objects) == 1
    assert code_objects[0].target == "hipv4-amdgcn-amd-amdhsa--gfx1100"
    assert len(code_objects[0].data) > 0


def test_parse_fatbin_data_real_coff_binary(test_assets_dir):
    """Parses the .hip_fat section of a real, compiled PE/COFF binary.

    Pure byte-format parsing, so this runs on any host OS, not just Windows.
    """
    binary = test_assets_dir / "bundled_binaries/windows/cov5/test_kernel_single.dll"
    if not binary.exists():
        pytest.skip(f"test asset not found: {binary}")

    data = CoffSurgery.load(binary).get_section_content(SECTION_HIP_FATBIN)

    bundles = parse_fatbin_data(data)
    assert len(bundles) == 1

    code_objects = extract_code_objects_from_fatbin(data)
    assert len(code_objects) == 1
    assert code_objects[0].target == "hipv4-amdgcn-amd-amdhsa--gfx1100"
    assert len(code_objects[0].data) > 0
