"""CCOB (Clang Code Object Bundle) parser and decompressor.

This module correctly handles compressed CCOB bundles by respecting the
totalSize field in the header, avoiding the bug in clang-offload-bundler
that reads beyond the bundle boundary.

This is a workaround for an incomplete fix in clang/lib/Driver/OffloadBundler.cpp
from commit efda523188c4. The llvm/lib/Object/OffloadBundle.cpp version was fixed
but the clang version was not, causing failures on ROCm libraries like librocblas.

Issue: https://github.com/ROCm/llvm-project/issues/448
Reference: llvm/lib/Object/OffloadBundle.cpp (fixed implementation)
"""

import struct
import zstandard as zstd
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile


@dataclass
class CCOBHeader:
    """Parsed CCOB header.

    Attributes:
        magic: Magic string (should be "CCOB")
        version: Format version (e.g., 0x00010003 for version 1.3)
        compression_method: Compression type (1 = zstd)
        total_size: Total size of this CCOB bundle (header + compressed data)
        uncompressed_size: Size after decompression
        hash: Truncated MD5 hash
    """

    magic: str
    version: int
    compression_method: int
    total_size: int
    uncompressed_size: int
    hash: int

    @classmethod
    def parse(cls, data: bytes) -> "CCOBHeader":
        """Parse CCOB header from bytes.

        Header format (32 bytes for version 1.3):
          Offset | Size | Field
          -------|------|------
          0x00   | 4    | Magic ("CCOB")
          0x04   | 2    | Version (uint16_t)
          0x06   | 2    | Compression method (uint16_t)
          0x08   | 8    | Total size (uint64_t)
          0x10   | 8    | Uncompressed size (uint64_t)
          0x18   | 8    | Hash (uint64_t)

        Args:
            data: At least 32 bytes starting with CCOB header

        Returns:
            Parsed CCOBHeader

        Raises:
            ValueError: If magic is not "CCOB" or header is malformed
        """
        if len(data) < 32:
            raise ValueError(f"Header too short: {len(data)} bytes (need 32)")

        magic = data[0:4].decode("ascii", errors="replace")
        if magic != "CCOB":
            raise ValueError(f"Invalid magic: {magic!r} (expected 'CCOB')")

        # Parse version to determine header format
        version_raw = struct.unpack("<I", data[4:8])[0]

        # Extract version number from lower 16 bits
        version = version_raw & 0xFFFF
        compression_method = (version_raw >> 16) & 0xFFFF

        # Version 1.3 uses 64-bit sizes
        if version == 3:
            total_size = struct.unpack("<Q", data[8:16])[0]
            uncompressed_size = struct.unpack("<Q", data[16:24])[0]
            hash_val = struct.unpack("<Q", data[24:32])[0]
        else:
            # Version 1.2 uses 32-bit sizes
            total_size = struct.unpack("<I", data[8:12])[0]
            uncompressed_size = struct.unpack("<I", data[12:16])[0]
            hash_val = struct.unpack("<Q", data[16:24])[0]

        return cls(
            magic=magic,
            version=version,
            compression_method=compression_method,
            total_size=total_size,
            uncompressed_size=uncompressed_size,
            hash=hash_val,
        )


@dataclass
class BundleEntry:
    """Entry in uncompressed bundle descriptor.

    Attributes:
        offset: Offset in bundle data where this code object starts
        size: Size of this code object in bytes
        triple_size: Size of triple string
        triple: Target triple (e.g., "hipv4-amdgcn-amd-amdhsa--gfx1100")
    """

    offset: int
    size: int
    triple_size: int
    triple: str


@dataclass
class UncompressedBundle:
    """Parsed uncompressed bundle.

    Attributes:
        magic: Magic string (should be "__CLANG_OFFLOAD_BUNDLE__")
        num_entries: Number of bundle entries
        entries: List of bundle entries
        data: Bytes that this bundle's entry offsets index into. `_parse_at()`
            trims this to the bundle's own extent, so that enumerating
            concatenated bundles never reads past one into the next and
            `len(data)` is the extent to advance by. `parse()` keeps the
            caller's full buffer, as it always has.
    """

    magic: str
    num_entries: int
    entries: list[BundleEntry]
    data: bytes

    @classmethod
    def parse(cls, data: bytes) -> "UncompressedBundle":
        """Parse uncompressed bundle format.

        Format:
          Offset | Size | Field
          -------|------|------
          0x00   | 24   | Magic ("__CLANG_OFFLOAD_BUNDLE__")
          0x18   | 8    | Number of entries (uint64_t)
          0x20+  | var  | Array of entry descriptors

        Entry descriptor:
          Offset | Size | Field
          -------|------|------
          0x00   | 8    | Offset (uint64_t)
          0x08   | 8    | Size (uint64_t)
          0x10   | 8    | Triple size (uint64_t)
          0x18   | var  | Triple string (not null-terminated)

        Args:
            data: Decompressed bundle data

        Returns:
            Parsed UncompressedBundle

        Raises:
            ValueError: If magic is wrong or format is invalid
        """
        # Public entry point: `data` is returned whole, as callers have always
        # received it, so that e.g. extract_all_code_objects() still sees every
        # concatenated bundle. Enumeration goes through _parse_at() instead.
        return cls._parse_at(data, 0, trim=False)

    @classmethod
    def _parse_at(
        cls, data: bytes, bundle_offset: int, *, trim: bool = True
    ) -> "UncompressedBundle":
        """Parse one bundle without copying the remaining concatenated input.

        With `trim` set, the returned bundle's `data` is cut to the bundle's
        own extent, so that enumerating concatenated bundles never reads past
        one into the next and `len(data)` is the amount to advance by. The
        descriptor validation above guarantees the extent never exceeds the
        remaining input, so the slice is always exactly that many bytes.

        Clear `trim` only when `bundle_offset` is 0 and the caller owns the
        whole buffer, since entry offsets are relative to the bundle, not to
        `data`; a `trim=False` bundle must therefore never be used to advance.

        `available_size` deliberately spans the rest of the input rather than
        this bundle, because nothing in the format marks where a bundle ends:
        there is no terminator, no trailing magic, no length outside the entry
        descriptors and no checksum (upstream's `WriteBundleEnd()` emits
        nothing). The descriptors are the only boundary information there is.

        The consequence for a truncated bundle is that its stale descriptors
        declare an extent reaching into the next bundle, which is then skipped.
        That is only partly detectable. While the swallowed bundle still
        extends past the corrupted extent it can be found and the true boundary
        recovered, but once it fits entirely inside that extent it stands in
        exactly the same relation to this bundle as a code object that happens
        to contain a bundle image -- which `parse_concatenated_bundles` must
        step over. The two are then indistinguishable, so no check is added
        here; callers parsing untrusted or possibly damaged input should
        validate the bundle count they expect.
        """
        available_size = len(data) - bundle_offset
        if available_size < 32:
            raise ValueError(f"Bundle too short: {available_size} bytes")

        magic = (
            data[bundle_offset : bundle_offset + 24]
            .rstrip(b"\x00")
            .decode("ascii", errors="replace")
        )
        if not magic.startswith("__CLANG_OFFLOAD_BUNDLE__"):
            raise ValueError(f"Invalid bundle magic: {magic!r}")

        num_entries = struct.unpack_from("<Q", data, bundle_offset + 24)[0]

        entries = []
        pos = bundle_offset + 32

        for i in range(num_entries):
            if pos + 24 > len(data):
                raise ValueError(f"Entry {i} header truncated at offset {pos}")

            offset = struct.unpack("<Q", data[pos : pos + 8])[0]
            size = struct.unpack("<Q", data[pos + 8 : pos + 16])[0]
            triple_size = struct.unpack("<Q", data[pos + 16 : pos + 24])[0]
            pos += 24

            if pos + triple_size > len(data):
                raise ValueError(f"Entry {i} triple truncated at offset {pos}")

            triple = data[pos : pos + triple_size].decode("ascii", errors="replace")
            pos += triple_size

            entries.append(
                BundleEntry(
                    offset=offset,
                    size=size,
                    triple_size=triple_size,
                    triple=triple,
                )
            )

        descriptor_size = pos - bundle_offset
        bundle_size = descriptor_size
        for entry_index, entry in enumerate(entries):
            entry_end = entry.offset + entry.size
            if entry_end > available_size:
                raise ValueError(
                    f"Entry {entry_index} payload truncated: end {entry_end}, "
                    f"available {available_size}"
                )
            if entry.size and entry.offset < descriptor_size:
                raise ValueError(
                    f"Entry {entry_index} payload overlaps bundle descriptors"
                )
            bundle_size = max(bundle_size, entry_end)

        return cls(
            magic=magic,
            num_entries=num_entries,
            entries=entries,
            data=(data[bundle_offset : bundle_offset + bundle_size] if trim else data),
        )

    def get_code_object(self, triple: str) -> bytes | None:
        """Get code object for a specific target triple.

        Args:
            triple: Target triple to search for

        Returns:
            Code object bytes, or None if not found
        """
        for entry in self.entries:
            if entry.triple == triple:
                return self.data[entry.offset : entry.offset + entry.size]
        return None

    def list_triples(self) -> list[str]:
        """Get list of all target triples in this bundle.

        Returns:
            List of triple strings
        """
        return [entry.triple for entry in self.entries]


def decompress_ccob(data: bytes) -> bytes:
    """Decompress CCOB bundle data.

    This correctly respects the totalSize field in the CCOB header,
    avoiding the bug in clang-offload-bundler that reads beyond the
    bundle boundary.

    Args:
        data: CCOB bundle data (header + compressed data)

    Returns:
        Decompressed bundle data

    Raises:
        ValueError: If header is invalid or decompression fails
    """
    header = CCOBHeader.parse(data)

    # Key fix: Only read totalSize bytes, not to end of buffer
    if len(data) < header.total_size:
        raise ValueError(
            f"Data too short: {len(data)} bytes, header says {header.total_size}"
        )

    # Extract compressed data using totalSize (not reading to EOF!)
    # Version 3 has 64-bit size fields (32-byte header), earlier versions use 32-bit (24-byte header)
    header_size = 32 if header.version == 3 else 24
    compressed_data = data[header_size : header.total_size]

    # Decompress using zstd
    if header.compression_method != 1:
        raise ValueError(f"Unsupported compression method: {header.compression_method}")

    dctx = zstd.ZstdDecompressor()
    try:
        decompressed = dctx.decompress(
            compressed_data, max_output_size=header.uncompressed_size
        )
    except zstd.ZstdError as e:
        raise ValueError(f"Decompression failed: {e}") from e

    # Verify size
    if len(decompressed) != header.uncompressed_size:
        raise ValueError(
            f"Size mismatch: decompressed {len(decompressed)} bytes, "
            f"expected {header.uncompressed_size}"
        )

    return decompressed


def parse_ccob_file(path: Path) -> UncompressedBundle:
    """Parse and decompress a CCOB bundle file.

    Args:
        path: Path to CCOB bundle file

    Returns:
        Parsed uncompressed bundle

    Raises:
        ValueError: If file is invalid or decompression fails
    """
    data = path.read_bytes()
    decompressed = decompress_ccob(data)
    return UncompressedBundle.parse(decompressed)


def extract_ccob_from_binary(binary_path: Path, output_dir: Path) -> dict[str, Path]:
    """Extract code objects from a binary's .hip_fatbin section.

    This is a convenience function that:
    1. Extracts .hip_fatbin section using objcopy
    2. Decompresses the CCOB bundle
    3. Extracts individual code objects to files

    Args:
        binary_path: Path to binary with .hip_fatbin section
        output_dir: Directory to write extracted code objects

    Returns:
        Dict mapping target triples to extracted file paths

    Raises:
        ValueError: If extraction or parsing fails
        subprocess.CalledProcessError: If objcopy fails
    """
    # Extract .hip_fatbin section
    with tempfile.NamedTemporaryFile(suffix=".fatbin", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        subprocess.run(
            ["objcopy", "--dump-section", f".hip_fatbin={tmp_path}", str(binary_path)],
            check=True,
            capture_output=True,
        )

        # Parse and extract
        bundle = parse_ccob_file(tmp_path)

        output_dir.mkdir(parents=True, exist_ok=True)
        extracted = {}

        for entry in bundle.entries:
            # Create filename from triple
            triple = entry.triple
            # Remove host entries
            if "host-" in triple:
                continue

            # Extract architecture (e.g., gfx1100 from hipv4-amdgcn-amd-amdhsa--gfx1100)
            parts = triple.split("--")
            if len(parts) >= 2:
                arch = parts[-1]
            else:
                arch = triple.replace("/", "_").replace("-", "_")

            output_file = output_dir / f"{arch}.hsaco"
            code_obj = bundle.get_code_object(triple)
            if code_obj:
                output_file.write_bytes(code_obj)
                extracted[triple] = output_file

        return extracted

    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def list_ccob_targets(data: bytes) -> list[str]:
    """List target triples in a CCOB bundle.

    Args:
        data: CCOB bundle data

    Returns:
        List of target triple strings

    Raises:
        ValueError: If parsing fails
    """
    decompressed = decompress_ccob(data)
    bundle = UncompressedBundle.parse(decompressed)
    return bundle.list_triples()


# =============================================================================
# Concatenated Bundle Support
# =============================================================================
#
# Libraries built with -fgpu-rdc (relocatable device code) have multiple
# __CLANG_OFFLOAD_BUNDLE__ blocks concatenated in the .hip_fatbin section,
# one per translation unit. clang-offload-bundler only sees the first bundle,
# so we handle all of them here.

UNCOMPRESSED_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def parse_concatenated_bundles(data: bytes) -> list[UncompressedBundle]:
    """Parse all concatenated uncompressed bundles in data.

    Each bundle's extent comes from its own entry descriptors, so a complete
    bundle embedded in a code-object payload is stepped over rather than
    reported as a sibling.

    Known limitation, corrupted input only: a bundle's extent is validated
    against the rest of the input, not against its own real end, because the
    format gives no way to know that end independently. If a bundle is
    truncated, its descriptors keep declaring the pre-truncation extent, which
    then reaches into the following bundle. That bundle is skipped and the
    `bundle_index` of everything after it shifts down by one. The condition is
    not detected here; see `_parse_at` for why it is not generally detectable.

    Args:
        data: Raw fatbin data containing one or more concatenated bundles

    Returns:
        List of parsed UncompressedBundle objects

    Raises:
        ValueError: If no bundles found or a bundle is malformed
    """
    offset = data.find(UNCOMPRESSED_BUNDLE_MAGIC)
    if offset == -1:
        raise ValueError("No bundle headers found in data")

    bundles = []
    while offset != -1:
        bundle = UncompressedBundle._parse_at(data, offset)
        bundles.append(bundle)
        offset = data.find(UNCOMPRESSED_BUNDLE_MAGIC, offset + len(bundle.data))

    return bundles


@dataclass
class ExtractedCodeObject:
    """A code object extracted from a concatenated bundle.

    Attributes:
        target: Target triple (e.g., "hipv4-amdgcn-amd-amdhsa--gfx1100")
        data: Raw code object bytes
        bundle_index: Index of source bundle (0-based)
    """

    target: str
    data: bytes
    bundle_index: int


def extract_all_code_objects(data: bytes) -> list[ExtractedCodeObject]:
    """Extract all code objects from all concatenated bundles.

    Args:
        data: Raw fatbin data containing one or more concatenated bundles

    Returns:
        List of ExtractedCodeObject with target, data, and source bundle index
    """
    bundles = parse_concatenated_bundles(data)
    code_objects = []

    for bundle_idx, bundle in enumerate(bundles):
        for entry in bundle.entries:
            # Skip host entries (empty or x86 code we don't need)
            if entry.triple.startswith("host"):
                continue
            obj_data = bundle.data[entry.offset : entry.offset + entry.size]
            code_objects.append(
                ExtractedCodeObject(
                    target=entry.triple,
                    data=obj_data,
                    bundle_index=bundle_idx,
                )
            )

    return code_objects


def extract_code_objects_by_target(
    data: bytes,
) -> dict[str, list[bytes]]:
    """Extract code objects grouped by target from concatenated bundles.

    Handles both single bundles and multiple concatenated bundles (RDC case).

    Args:
        data: Raw fatbin data containing one or more concatenated bundles

    Returns:
        Dictionary mapping target triple to list of code object bytes
    """
    from collections import defaultdict

    extracted = extract_all_code_objects(data)
    by_target: dict[str, list[bytes]] = defaultdict(list)

    for obj in extracted:
        by_target[obj.target].append(obj.data)

    return dict(by_target)


# =============================================================================
# Unified Fatbin Entry Points
# =============================================================================
#
# These functions handle ALL fatbin formats through a single entry point:
# - CCOB-compressed bundles (start with "CCOB" magic)
# - Single uncompressed bundles (__CLANG_OFFLOAD_BUNDLE__)
# - Concatenated uncompressed bundles (multiple __CLANG_OFFLOAD_BUNDLE__)
# - Mixed: multiple CCOBs back-to-back (multi-TU binaries)

CCOB_MAGIC = b"CCOB"


def _find_next_magic(data: bytes, start: int) -> int:
    """Find the next CCOB or uncompressed bundle magic starting at `start`.

    Returns the offset, or -1 if neither is found.
    """
    next_ccob = data.find(CCOB_MAGIC, start)
    next_uncompressed = data.find(UNCOMPRESSED_BUNDLE_MAGIC, start)
    candidates = [c for c in [next_ccob, next_uncompressed] if c != -1]
    if candidates:
        return min(candidates)
    return -1


def parse_fatbin_data(data: bytes) -> list[UncompressedBundle]:
    """Parse fatbin data in any supported format.

    A .hip_fatbin section can contain multiple back-to-back bundles, each
    independently compressed (CCOB) or uncompressed. Compressed bundles use
    the total size in their header; uncompressed bundles use the maximum
    descriptor or payload end. Magic scanning starts after the complete bundle,
    so magic bytes inside code objects cannot be mistaken for another header.

    Note: All reads use index slicing with explicit offsets rather than
    ``data[offset:]`` to avoid O(n) copies of the remaining buffer on
    every iteration. For multi-MB fatbins with inter-block padding this
    is the difference between seconds and hours.

    Args:
        data: Raw fatbin data bytes

    Returns:
        List of parsed UncompressedBundle objects

    Raises:
        ValueError: If data format is not recognized
    """
    bundles: list[UncompressedBundle] = []
    data_len = len(data)
    offset = _find_next_magic(data, 0)
    if offset == -1:
        raise ValueError(f"Unrecognized fatbin format: first 4 bytes are {data[:4]!r}")

    while 0 <= offset < data_len:
        if data[offset : offset + 4] == CCOB_MAGIC:
            # Compressed bundle. Parse header at offset (small slice)
            # to get totalSize, then decompress just that range.
            header = CCOBHeader.parse(data[offset : offset + 32])
            decompressed = decompress_ccob(data[offset : offset + header.total_size])
            bundles.extend(parse_concatenated_bundles(decompressed))
            offset += header.total_size

        elif data[offset : offset + 24] == UNCOMPRESSED_BUNDLE_MAGIC:
            bundle = UncompressedBundle._parse_at(data, offset)
            bundles.append(bundle)
            offset += len(bundle.data)

        else:
            # Should not happen since we always seek to next magic,
            # but guard against it.
            offset += 1
            continue

        # Skip padding to next magic in one shot.
        if offset < data_len:
            offset = _find_next_magic(data, offset)

    if not bundles:
        raise ValueError(f"Unrecognized fatbin format: first 4 bytes are {data[:4]!r}")

    return bundles


def extract_code_objects_from_fatbin(data: bytes) -> list[ExtractedCodeObject]:
    """Extract all device code objects from fatbin data in any format.

    Unified entry point that handles CCOB, single bundle, and concatenated
    bundles. Host entries are excluded.

    Args:
        data: Raw fatbin data bytes

    Returns:
        List of ExtractedCodeObject (host entries excluded)

    Raises:
        ValueError: If data format is not recognized
    """
    bundles = parse_fatbin_data(data)
    code_objects = []

    for bundle_idx, bundle in enumerate(bundles):
        for entry in bundle.entries:
            if entry.triple.startswith("host"):
                continue
            obj_data = bundle.data[entry.offset : entry.offset + entry.size]
            code_objects.append(
                ExtractedCodeObject(
                    target=entry.triple,
                    data=obj_data,
                    bundle_index=bundle_idx,
                )
            )

    return code_objects
