# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for ingest plugins (cubin, fatbin, host ELF).

Tests construct minimal binary headers using struct to exercise
detection and extraction logic without needing real GPU binaries.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from gpu_extract.base import IngestPlugin
from gpu_extract.plugins.cubin import CubinIngestPlugin
from gpu_extract.plugins.fatbin import FATBIN_MAGIC, FatbinIngestPlugin
from gpu_extract.plugins.host_elf import HostElfIngestPlugin
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Helpers: Minimal ELF and fatbin construction
# ---------------------------------------------------------------------------


def _make_elf_header(
    ei_class: int = 2,  # 1=32-bit, 2=64-bit
    ei_data: int = 1,  # 1=little-endian
    e_machine: int = 190,  # EM_CUDA
    e_flags: int = 0x50,  # SM version (80 decimal -> sm_80)
    e_shoff: int = 0,
    e_shentsize: int = 0,
    e_shnum: int = 0,
    e_shstrndx: int = 0,
) -> bytes:
    """Build a minimal 64-bit little-endian ELF header."""
    endian = "<" if ei_data == 1 else ">"

    # ELF ident (16 bytes)
    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = ei_class
    e_ident[5] = ei_data
    e_ident[6] = 1  # EV_CURRENT
    e_ident[7] = 0  # ELFOSABI_NONE

    if ei_class == 2:
        # 64-bit ELF header (64 bytes total)
        hdr = struct.pack(
            f"{endian}HHIQQQIHHHHHH",
            2,  # e_type: ET_EXEC
            e_machine,  # e_machine
            1,  # e_version: EV_CURRENT
            0,  # e_entry
            0,  # e_phoff
            e_shoff,  # e_shoff
            e_flags,  # e_flags
            64,  # e_ehsize
            0,  # e_phentsize
            0,  # e_phnum
            e_shentsize,  # e_shentsize
            e_shnum,  # e_shnum
            e_shstrndx,  # e_shstrndx
        )
    else:
        # 32-bit ELF header (52 bytes total)
        hdr = struct.pack(
            f"{endian}HHIIIIIHHHHHH",
            2,  # e_type
            e_machine,  # e_machine
            1,  # e_version
            0,  # e_entry
            0,  # e_phoff
            e_shoff,  # e_shoff
            e_flags,  # e_flags
            52,  # e_ehsize
            0,  # e_phentsize
            0,  # e_phnum
            e_shentsize,  # e_shentsize
            e_shnum,  # e_shnum
            e_shstrndx,  # e_shstrndx
        )

    return bytes(e_ident) + hdr


def _make_cubin(
    sm_version: int = 80,
    kernel_names: list[str] | None = None,
) -> bytes:
    """Build a minimal cubin (CUDA ELF) with section headers.

    Creates a valid-enough ELF with:
    - ELF header (64 bytes)
    - Section header string table
    - Section headers for: NULL, .shstrtab, .text.<kernel> for each kernel
    """
    if kernel_names is None:
        kernel_names = ["my_kernel"]

    endian = "<"

    # Build string table
    strings = [b"\x00"]  # null entry
    string_offsets = {"": 0}
    pos = 1
    section_names = [".shstrtab"]
    for kname in kernel_names:
        section_names.append(f".text.{kname}")

    for name in section_names:
        name_bytes = name.encode("ascii") + b"\x00"
        string_offsets[name] = pos
        strings.append(name_bytes)
        pos += len(name_bytes)

    strtab_data = b"".join(strings)

    # Layout:
    # [0..63]    ELF header
    # [64..64+len(strtab)]  shstrtab section data
    # [after strtab, aligned]  section headers

    elf_header_size = 64
    strtab_offset = elf_header_size
    strtab_size = len(strtab_data)

    # Align section headers to 8 bytes
    sh_start = (strtab_offset + strtab_size + 7) & ~7

    # Section headers: NULL + shstrtab + one per kernel
    num_sections = 2 + len(kernel_names)
    sh_entsize = 64  # Elf64_Shdr size
    shstrndx = 1  # .shstrtab is section 1

    # Build ELF header
    elf_hdr = _make_elf_header(
        ei_class=2,
        ei_data=1,
        e_machine=190,
        e_flags=sm_version,
        e_shoff=sh_start,
        e_shentsize=sh_entsize,
        e_shnum=num_sections,
        e_shstrndx=shstrndx,
    )

    # Build section headers
    section_headers = bytearray()

    # Section 0: NULL
    section_headers += struct.pack(
        f"{endian}IIQQQQIIQQ",
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )

    # Section 1: .shstrtab
    section_headers += struct.pack(
        f"{endian}IIQQQQIIQQ",
        string_offsets[".shstrtab"],  # sh_name
        3,  # sh_type: SHT_STRTAB
        0,  # sh_flags
        0,  # sh_addr
        strtab_offset,  # sh_offset
        strtab_size,  # sh_size
        0,  # sh_link
        0,  # sh_info
        1,  # sh_addralign
        0,  # sh_entsize
    )

    # Sections for each kernel: .text.<name>
    for kname in kernel_names:
        sec_name = f".text.{kname}"
        section_headers += struct.pack(
            f"{endian}IIQQQQIIQQ",
            string_offsets[sec_name],  # sh_name
            1,  # sh_type: SHT_PROGBITS
            6,  # sh_flags: SHF_ALLOC | SHF_EXECINSTR
            0x1000,  # sh_addr
            0,  # sh_offset (no actual code data)
            128,  # sh_size (fake)
            0,  # sh_link
            0,  # sh_info
            16,  # sh_addralign
            0,  # sh_entsize
        )

    # Assemble the full cubin
    total_size = sh_start + len(section_headers)
    cubin = bytearray(total_size)
    cubin[0 : len(elf_hdr)] = elf_hdr
    cubin[strtab_offset : strtab_offset + strtab_size] = strtab_data
    cubin[sh_start : sh_start + len(section_headers)] = section_headers

    return bytes(cubin)


#: The two entry-header layouts seen in the wild, and where each puts the SM.
#:
#: CUDA 11.x writes a 32-byte header with ``sm_version`` at +20. CUDA 12.x
#: writes 64 bytes and moved the field to +28; +20 then holds the high half of
#: ``compressed_size``, which reads as zero, so a parser that always reads +20
#: labels every CUDA 12.x cubin ``sm_0`` -> ``"unknown"``.
#:
#: Only the 32-byte form was ever built here, so the corrected branch had no
#: synthetic coverage at all: reverting the fix changed nothing any test in
#: this file could see.
_CUDA_11_HEADER_SIZE = 32
_CUDA_11_SM_OFFSET = 20
_CUDA_12_HEADER_SIZE = 64
_CUDA_12_SM_OFFSET = 28

_SM_OFFSET_BY_HEADER_SIZE = {
    _CUDA_11_HEADER_SIZE: _CUDA_11_SM_OFFSET,
    _CUDA_12_HEADER_SIZE: _CUDA_12_SM_OFFSET,
}


def _make_fatbin_entry(
    cubin_data: bytes,
    sm_version: int = 80,
    kind: int = 2,  # ELF
    entry_header_size: int = _CUDA_11_HEADER_SIZE,
) -> bytes:
    """Build a single fatbin entry (header + cubin payload).

    *entry_header_size* selects the layout: 32 for CUDA 11.x, 64 for CUDA 12.x.
    The SM field goes wherever that layout puts it, and nowhere else -- writing
    it at both offsets would make a parser reading the wrong one look correct.
    """
    sm_offset = _SM_OFFSET_BY_HEADER_SIZE[entry_header_size]
    payload_size = len(cubin_data)

    header = bytearray(entry_header_size)
    struct.pack_into("<HHI", header, 0, kind, 0, entry_header_size)
    struct.pack_into("<Q", header, 8, payload_size)
    struct.pack_into("<I", header, sm_offset, sm_version)

    return bytes(header) + cubin_data


def _make_fatbin(
    entries: list[tuple] | None = None,
    entry_header_size: int = _CUDA_11_HEADER_SIZE,
) -> bytes:
    """Build a minimal fatbin container.

    Each entry in *entries* is ``(cubin_data, sm_version)``.
    """
    if entries is None:
        cubin = _make_cubin(sm_version=80)
        entries = [(cubin, 80)]

    # Build fatbin entries
    all_entries = bytearray()
    for cubin_data, sm_ver in entries:
        entry = _make_fatbin_entry(cubin_data, sm_version=sm_ver, entry_header_size=entry_header_size)
        all_entries.extend(entry)

    # Fatbin container header: magic(4) + version(2) + header_size(2) + total_size(8)
    header_size = 16
    total_size = len(all_entries)

    fatbin_header = struct.pack(
        "<IHH",
        FATBIN_MAGIC,
        1,  # version
        header_size,  # header_size
    )
    fatbin_header += struct.pack("<Q", total_size)

    return fatbin_header + bytes(all_entries)


def _make_host_elf_with_nv_fatbin(fatbin_data: bytes) -> bytes:
    """Build a minimal host ELF (x86_64) with a .nv_fatbin section.

    Layout:
    - ELF header (64 bytes)
    - fatbin section data (at offset 64)
    - shstrtab data (after fatbin)
    - section headers (after shstrtab, aligned)
    """
    endian = "<"

    # String table entries
    strings = [b"\x00"]  # null
    pos = 1

    name_offsets = {}
    for name in [".shstrtab", ".nv_fatbin"]:
        name_bytes = name.encode("ascii") + b"\x00"
        name_offsets[name] = pos
        strings.append(name_bytes)
        pos += len(name_bytes)

    strtab_data = b"".join(strings)

    # Layout calculation
    elf_header_size = 64
    fatbin_offset = elf_header_size
    fatbin_size = len(fatbin_data)

    strtab_offset = fatbin_offset + fatbin_size
    strtab_size = len(strtab_data)

    # Align section headers
    sh_start = (strtab_offset + strtab_size + 7) & ~7

    num_sections = 3  # NULL + .shstrtab + .nv_fatbin
    sh_entsize = 64  # Elf64_Shdr

    # Build ELF header (x86_64, e_machine=62)
    elf_hdr = _make_elf_header(
        ei_class=2,
        ei_data=1,
        e_machine=62,  # EM_X86_64
        e_flags=0,
        e_shoff=sh_start,
        e_shentsize=sh_entsize,
        e_shnum=num_sections,
        e_shstrndx=1,  # .shstrtab is section 1
    )

    # Section headers
    section_headers = bytearray()

    # Section 0: NULL
    section_headers += struct.pack(f"{endian}IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    # Section 1: .shstrtab
    section_headers += struct.pack(
        f"{endian}IIQQQQIIQQ",
        name_offsets[".shstrtab"],
        3,  # SHT_STRTAB
        0,
        0,
        strtab_offset,
        strtab_size,
        0,
        0,
        1,
        0,
    )

    # Section 2: .nv_fatbin
    section_headers += struct.pack(
        f"{endian}IIQQQQIIQQ",
        name_offsets[".nv_fatbin"],
        1,  # SHT_PROGBITS
        2,  # SHF_ALLOC
        0,
        fatbin_offset,
        fatbin_size,
        0,
        0,
        8,
        0,
    )

    # Assemble
    total_size = sh_start + len(section_headers)
    data = bytearray(total_size)
    data[0 : len(elf_hdr)] = elf_hdr
    data[fatbin_offset : fatbin_offset + fatbin_size] = fatbin_data
    data[strtab_offset : strtab_offset + strtab_size] = strtab_data
    data[sh_start : sh_start + len(section_headers)] = section_headers

    return bytes(data)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cubin_plugin() -> CubinIngestPlugin:
    return CubinIngestPlugin()


@pytest.fixture
def fatbin_plugin() -> FatbinIngestPlugin:
    return FatbinIngestPlugin()


@pytest.fixture
def host_elf_plugin() -> HostElfIngestPlugin:
    return HostElfIngestPlugin()


@pytest.fixture
def cubin_bytes() -> bytes:
    return _make_cubin(sm_version=80, kernel_names=["my_kernel"])


@pytest.fixture
def fatbin_bytes() -> bytes:
    cubin = _make_cubin(sm_version=80)
    return _make_fatbin([(cubin, 80)])


@pytest.fixture
def host_elf_bytes(fatbin_bytes: bytes) -> bytes:
    return _make_host_elf_with_nv_fatbin(fatbin_bytes)


# ---------------------------------------------------------------------------
# CubinIngestPlugin tests
# ---------------------------------------------------------------------------


class TestCubinIngestPlugin:
    """Tests for the .cubin ingest plugin."""

    def test_protocol_conformance(self, cubin_plugin: CubinIngestPlugin) -> None:
        """CubinIngestPlugin satisfies IngestPlugin protocol."""
        assert isinstance(cubin_plugin, IngestPlugin)

    def test_detect_valid_cubin(self, cubin_plugin: CubinIngestPlugin, cubin_bytes: bytes) -> None:
        """detect() returns True for a valid CUDA ELF."""
        assert cubin_plugin.detect(Path("/fake/test.cubin"), cubin_bytes) is True

    def test_detect_rejects_non_cuda_elf(self, cubin_plugin: CubinIngestPlugin) -> None:
        """detect() returns False for a non-CUDA ELF (e.g. x86_64)."""
        x86_elf = _make_elf_header(e_machine=62)  # EM_X86_64
        assert cubin_plugin.detect(Path("/fake/test.elf"), x86_elf) is False

    def test_detect_rejects_short_data(self, cubin_plugin: CubinIngestPlugin) -> None:
        """detect() returns False for data shorter than the ELF header."""
        assert cubin_plugin.detect(Path("/fake/test.cubin"), b"\x7fELF") is False

    def test_detect_rejects_non_elf(self, cubin_plugin: CubinIngestPlugin) -> None:
        """detect() returns False for non-ELF data."""
        assert cubin_plugin.detect(Path("/fake/test.cubin"), b"NOT AN ELF FILE AT ALL") is False

    def test_detect_32bit_cubin(self, cubin_plugin: CubinIngestPlugin) -> None:
        """detect() works for a 32-bit CUDA ELF."""
        cubin32 = _make_elf_header(ei_class=1, e_machine=190, e_flags=50)
        assert cubin_plugin.detect(Path("/fake/test.cubin"), cubin32) is True

    def test_extract_cubin(self, cubin_plugin: CubinIngestPlugin, cubin_bytes: bytes, tmp_path: Path) -> None:
        """extract() yields a single GPUCodeBlob with correct metadata."""
        cubin_file = tmp_path / "test.cubin"
        cubin_file.write_bytes(cubin_bytes)

        blobs = list(cubin_plugin.extract(cubin_file))
        assert len(blobs) == 1

        blob = blobs[0]
        assert isinstance(blob, GPUCodeBlob)
        assert blob.vendor == "nvidia"
        assert blob.target_arch == "sm_80"
        assert blob.container_format == "cubin"
        assert blob.extraction_method == "cubin"
        assert blob.raw_bytes == cubin_bytes
        assert blob.source_artifact == cubin_file

    def test_extract_parses_kernel_names(self, cubin_plugin: CubinIngestPlugin, tmp_path: Path) -> None:
        """extract() finds kernel names from .text.* sections."""
        cubin = _make_cubin(sm_version=75, kernel_names=["kernel_a", "kernel_b"])
        cubin_file = tmp_path / "multi.cubin"
        cubin_file.write_bytes(cubin)

        blobs = list(cubin_plugin.extract(cubin_file))
        assert len(blobs) == 1

        blob = blobs[0]
        assert blob.target_arch == "sm_75"
        assert "kernel_names" in blob.container_metadata
        kernel_names = blob.container_metadata["kernel_names"]
        assert "kernel_a" in kernel_names
        assert "kernel_b" in kernel_names

    def test_extract_sm_version(self, cubin_plugin: CubinIngestPlugin, tmp_path: Path) -> None:
        """SM version is correctly parsed from ELF flags."""
        for sm in [50, 60, 70, 75, 80, 86, 89, 90]:
            cubin = _make_cubin(sm_version=sm)
            cubin_file = tmp_path / f"sm{sm}.cubin"
            cubin_file.write_bytes(cubin)
            blobs = list(cubin_plugin.extract(cubin_file))
            assert blobs[0].target_arch == f"sm_{sm}", f"Expected sm_{sm}"

    def test_supported_extensions(self, cubin_plugin: CubinIngestPlugin) -> None:
        """Plugin declares .cubin as supported extension."""
        assert ".cubin" in cubin_plugin.supported_extensions

    def test_supported_magic_bytes(self, cubin_plugin: CubinIngestPlugin) -> None:
        """Plugin declares ELF magic bytes."""
        assert b"\x7fELF" in cubin_plugin.supported_magic_bytes


# ---------------------------------------------------------------------------
# FatbinIngestPlugin tests
# ---------------------------------------------------------------------------


class TestFatbinIngestPlugin:
    """Tests for the .fatbin ingest plugin."""

    def test_protocol_conformance(self, fatbin_plugin: FatbinIngestPlugin) -> None:
        """FatbinIngestPlugin satisfies IngestPlugin protocol."""
        assert isinstance(fatbin_plugin, IngestPlugin)

    def test_detect_valid_fatbin(self, fatbin_plugin: FatbinIngestPlugin, fatbin_bytes: bytes) -> None:
        """detect() returns True for valid fatbin data."""
        assert fatbin_plugin.detect(Path("/fake/test.fatbin"), fatbin_bytes) is True

    def test_detect_rejects_non_fatbin(self, fatbin_plugin: FatbinIngestPlugin) -> None:
        """detect() returns False for non-fatbin data."""
        assert fatbin_plugin.detect(Path("/fake/test.fatbin"), b"\x00\x00\x00\x00") is False

    def test_detect_rejects_short_data(self, fatbin_plugin: FatbinIngestPlugin) -> None:
        """detect() returns False for data shorter than 4 bytes."""
        assert fatbin_plugin.detect(Path("/fake/test.fatbin"), b"\x50\xed") is False

    def test_detect_rejects_elf(self, fatbin_plugin: FatbinIngestPlugin) -> None:
        """detect() returns False for ELF data (not a fatbin)."""
        elf = _make_elf_header()
        assert fatbin_plugin.detect(Path("/fake/test.fatbin"), elf) is False

    def test_extract_single_cubin(self, fatbin_plugin: FatbinIngestPlugin, fatbin_bytes: bytes, tmp_path: Path) -> None:
        """extract() yields one blob from a single-cubin fatbin."""
        fatbin_file = tmp_path / "test.fatbin"
        fatbin_file.write_bytes(fatbin_bytes)

        blobs = list(fatbin_plugin.extract(fatbin_file))
        assert len(blobs) == 1

        blob = blobs[0]
        assert blob.vendor == "nvidia"
        assert blob.target_arch == "sm_80"
        assert blob.container_format == "fatbin_extracted"
        assert blob.extraction_method == "fatbin"

    def test_extract_multiple_cubins(self, fatbin_plugin: FatbinIngestPlugin, tmp_path: Path) -> None:
        """extract() yields multiple blobs from a multi-cubin fatbin."""
        cubin_80 = _make_cubin(sm_version=80)
        cubin_86 = _make_cubin(sm_version=86)
        fatbin = _make_fatbin([(cubin_80, 80), (cubin_86, 86)])

        fatbin_file = tmp_path / "multi.fatbin"
        fatbin_file.write_bytes(fatbin)

        blobs = list(fatbin_plugin.extract(fatbin_file))
        assert len(blobs) == 2

        archs = {b.target_arch for b in blobs}
        assert "sm_80" in archs
        assert "sm_86" in archs

    def test_supported_extensions(self, fatbin_plugin: FatbinIngestPlugin) -> None:
        """Plugin declares .fatbin as supported extension."""
        assert ".fatbin" in fatbin_plugin.supported_extensions

    def test_fatbin_magic_bytes(self, fatbin_plugin: FatbinIngestPlugin) -> None:
        """Fatbin magic bytes are correct."""
        assert fatbin_plugin.supported_magic_bytes == [b"\x50\xed\x55\xba"]

    @pytest.mark.parametrize(
        ("entry_header_size", "layout"),
        [(_CUDA_11_HEADER_SIZE, "CUDA 11.x, sm at +20"), (_CUDA_12_HEADER_SIZE, "CUDA 12.x, sm at +28")],
    )
    def test_sm_version_is_read_from_the_offset_the_layout_uses(
        self, fatbin_plugin: FatbinIngestPlugin, tmp_path: Path, entry_header_size: int, layout: str
    ) -> None:
        """Both entry-header layouts must decode to the same architecture.

        Reading +20 unconditionally is the bug: the CUDA 12.x case then comes
        back ``"unknown"``. Reading +28 unconditionally is the mirror image and
        breaks CUDA 11.x, so both directions are covered.
        """
        fatbin_file = tmp_path / f"entry_{entry_header_size}.fatbin"
        fatbin_file.write_bytes(_make_fatbin([(_make_cubin(sm_version=86), 86)], entry_header_size=entry_header_size))

        blobs = list(fatbin_plugin.extract(fatbin_file))
        assert len(blobs) == 1, layout
        assert blobs[0].target_arch == "sm_86", layout
        assert blobs[0].container_metadata["fatbin_entry_header_size"] == entry_header_size
        assert blobs[0].container_metadata["fatbin_sm_version"] == 86

    def test_the_two_layouts_really_do_differ(self) -> None:
        """The builder must put the SM in one place per layout, not both.

        A builder that wrote the value at +20 *and* +28 would make both cases
        above pass under either bug. This asserts the two headers disagree at
        the offset that matters.
        """
        cubin = _make_cubin(sm_version=86)
        eleven = _make_fatbin_entry(cubin, sm_version=86, entry_header_size=_CUDA_11_HEADER_SIZE)
        twelve = _make_fatbin_entry(cubin, sm_version=86, entry_header_size=_CUDA_12_HEADER_SIZE)

        assert struct.unpack_from("<I", eleven, _CUDA_11_SM_OFFSET)[0] == 86
        assert struct.unpack_from("<I", twelve, _CUDA_12_SM_OFFSET)[0] == 86
        # The CUDA 12.x header's +20 slot is the high half of compressed_size,
        # and reads as zero -- which is exactly why the wrong read is silent.
        assert struct.unpack_from("<I", twelve, _CUDA_11_SM_OFFSET)[0] == 0

    def test_multiple_cuda_12_entries_each_keep_their_own_sm(
        self, fatbin_plugin: FatbinIngestPlugin, tmp_path: Path
    ) -> None:
        """The shape the committed ``saxpy_multi.fatbin`` fixture has."""
        entries = [(_make_cubin(sm_version=sm), sm) for sm in (80, 86, 90)]
        fatbin_file = tmp_path / "multi12.fatbin"
        fatbin_file.write_bytes(_make_fatbin(entries, entry_header_size=_CUDA_12_HEADER_SIZE))

        blobs = list(fatbin_plugin.extract(fatbin_file))
        assert [b.target_arch for b in blobs] == ["sm_80", "sm_86", "sm_90"]

    def test_extract_from_bytes(self, fatbin_plugin: FatbinIngestPlugin, fatbin_bytes: bytes) -> None:
        """extract_from_bytes() works on raw byte data."""
        blobs = list(
            fatbin_plugin.extract_from_bytes(
                fatbin_bytes,
                source_path=Path("/fake/test.fatbin"),
                extraction_prefix=["test"],
            )
        )
        assert len(blobs) == 1
        assert blobs[0].vendor == "nvidia"


# ---------------------------------------------------------------------------
# HostElfIngestPlugin tests
# ---------------------------------------------------------------------------


class TestHostElfIngestPlugin:
    """Tests for the host ELF ingest plugin."""

    def test_protocol_conformance(self, host_elf_plugin: HostElfIngestPlugin) -> None:
        """HostElfIngestPlugin satisfies IngestPlugin protocol."""
        assert isinstance(host_elf_plugin, IngestPlugin)

    def test_detect_host_elf_with_gpu_sections(
        self,
        host_elf_plugin: HostElfIngestPlugin,
        host_elf_bytes: bytes,
        tmp_path: Path,
    ) -> None:
        """detect() returns True for a host ELF with .nv_fatbin section."""
        elf_file = tmp_path / "host.elf"
        elf_file.write_bytes(host_elf_bytes)

        assert host_elf_plugin.detect(elf_file, host_elf_bytes) is True

    def test_detect_rejects_cubin(self, host_elf_plugin: HostElfIngestPlugin) -> None:
        """detect() returns False for a CUDA ELF (cubin)."""
        cubin = _make_elf_header(e_machine=190)
        assert host_elf_plugin.detect(Path("/fake/test.cubin"), cubin) is False

    def test_detect_rejects_plain_host_elf(self, host_elf_plugin: HostElfIngestPlugin, tmp_path: Path) -> None:
        """detect() returns False for a host ELF without GPU sections."""
        # Plain x86_64 ELF without .nv_fatbin
        plain_elf = _make_elf_header(e_machine=62)
        # Must write to file since detect reads the full file for section check
        elf_file = tmp_path / "plain.elf"
        elf_file.write_bytes(plain_elf)
        assert host_elf_plugin.detect(elf_file, plain_elf) is False

    def test_detect_rejects_non_elf(self, host_elf_plugin: HostElfIngestPlugin) -> None:
        """detect() returns False for non-ELF data."""
        assert host_elf_plugin.detect(Path("/fake/test.bin"), b"NOT ELF DATA") is False

    def test_extract_from_host_elf(
        self,
        host_elf_plugin: HostElfIngestPlugin,
        host_elf_bytes: bytes,
        tmp_path: Path,
    ) -> None:
        """extract() yields GPU blobs from embedded fatbin sections."""
        elf_file = tmp_path / "host.elf"
        elf_file.write_bytes(host_elf_bytes)

        blobs = list(host_elf_plugin.extract(elf_file))
        assert len(blobs) >= 1

        blob = blobs[0]
        assert blob.vendor == "nvidia"
        assert blob.target_arch == "sm_80"
        assert blob.container_format == "fatbin_extracted"
        assert "host.elf" in blob.extraction_path[0]

    def test_supported_extensions(self, host_elf_plugin: HostElfIngestPlugin) -> None:
        """Plugin supports expected extensions including extensionless."""
        assert ".elf" in host_elf_plugin.supported_extensions
        assert "" in host_elf_plugin.supported_extensions


# ---------------------------------------------------------------------------
# Cross-plugin integration tests
# ---------------------------------------------------------------------------


class TestIngestIntegration:
    """Integration tests spanning multiple ingest plugins."""

    def test_cubin_plugin_rejects_fatbin(self, cubin_plugin: CubinIngestPlugin, fatbin_bytes: bytes) -> None:
        """Cubin plugin does not claim fatbin data."""
        assert cubin_plugin.detect(Path("/fake/test.fatbin"), fatbin_bytes) is False

    def test_fatbin_plugin_rejects_cubin(self, fatbin_plugin: FatbinIngestPlugin, cubin_bytes: bytes) -> None:
        """Fatbin plugin does not claim cubin data."""
        assert fatbin_plugin.detect(Path("/fake/test.cubin"), cubin_bytes) is False

    def test_all_plugins_have_unique_names(self) -> None:
        """All ingest plugins have distinct name attributes."""
        names = {
            CubinIngestPlugin.name,
            FatbinIngestPlugin.name,
            HostElfIngestPlugin.name,
        }
        assert len(names) == 3

    def test_blob_ids_are_sha256(self, cubin_plugin: CubinIngestPlugin, tmp_path: Path) -> None:
        """GPUCodeBlob.blob_id is a valid SHA-256 hex digest."""
        import hashlib

        cubin = _make_cubin()
        cubin_file = tmp_path / "test.cubin"
        cubin_file.write_bytes(cubin)

        blobs = list(cubin_plugin.extract(cubin_file))
        assert len(blobs) == 1
        expected_id = hashlib.sha256(cubin).hexdigest()
        assert blobs[0].blob_id == expected_id
