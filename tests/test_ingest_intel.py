# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the Intel ZE Binary ingest plugin.

Tests construct minimal ZE binary (EM_INTELGT=205) ELF headers using
struct to exercise detection and extraction logic without needing
real Intel GPU binaries.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from gpu_extract.base import IngestPlugin
from gpu_extract.plugins.ze_binary import ZeBinaryIngestPlugin
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Helpers: Minimal ZE Binary (Intel GPU ELF) construction
# ---------------------------------------------------------------------------


def _make_elf_header(
    ei_class: int = 2,  # 1=32-bit, 2=64-bit
    ei_data: int = 1,  # 1=little-endian
    e_machine: int = 205,  # EM_INTELGT
    e_flags: int = 0x18,  # XeHPG product family
    e_shoff: int = 0,
    e_shentsize: int = 0,
    e_shnum: int = 0,
    e_shstrndx: int = 0,
) -> bytes:
    """Build a minimal 64-bit little-endian ELF header."""
    endian = "<" if ei_data == 1 else ">"

    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = ei_class
    e_ident[5] = ei_data
    e_ident[6] = 1  # EV_CURRENT
    e_ident[7] = 0  # ELFOSABI_NONE

    if ei_class == 2:
        hdr = struct.pack(
            f"{endian}HHIQQQIHHHHHH",
            2,
            e_machine,
            1,
            0,
            0,
            e_shoff,
            e_flags,
            64,
            0,
            0,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        )
    else:
        hdr = struct.pack(
            f"{endian}HHIIIIIHHHHHH",
            2,
            e_machine,
            1,
            0,
            0,
            e_shoff,
            e_flags,
            52,
            0,
            0,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        )

    return bytes(e_ident) + hdr


def _make_ze_binary(
    product_family: int = 0x18,
    kernel_names: list[str] | None = None,
) -> bytes:
    """Build a minimal Intel ZE Binary ELF with section headers and symbol table.

    The output is parseable by :class:`ZeBinaryIngestPlugin`.
    """
    if kernel_names is None:
        kernel_names = ["saxpy"]

    endian = "<"

    # Build section string table
    shstrtab_names = [".shstrtab", ".strtab", ".symtab"]
    for kn in kernel_names:
        shstrtab_names.append(f".text.{kn}")

    shstrtab_parts = [b"\x00"]
    shstr_off: dict[str, int] = {"": 0}
    pos = 1
    for name in shstrtab_names:
        encoded = name.encode("ascii") + b"\x00"
        shstr_off[name] = pos
        shstrtab_parts.append(encoded)
        pos += len(encoded)
    shstrtab_data = b"".join(shstrtab_parts)

    # Symbol string table
    symstrtab_parts = [b"\x00"]
    symstr_off: dict[str, int] = {"": 0}
    spos = 1
    for kn in kernel_names:
        encoded = kn.encode("ascii") + b"\x00"
        symstr_off[kn] = spos
        symstrtab_parts.append(encoded)
        spos += len(encoded)
    symstrtab_data = b"".join(symstrtab_parts)

    text_data = b"\x00" * 128  # fake kernel code

    # Symbol table
    sym_null = struct.pack(f"{endian}IBBHQQ", 0, 0, 0, 0, 0, 0)
    sym_entries = sym_null
    for idx, kn in enumerate(kernel_names):
        st_info = (1 << 4) | 2  # STB_GLOBAL | STT_FUNC
        shndx = 4 + idx
        sym_entries += struct.pack(
            f"{endian}IBBHQQ",
            symstr_off[kn],
            st_info,
            0,
            shndx,
            0x1000,
            len(text_data),
        )
    symtab_data = sym_entries

    # Layout
    hdr_size = 64
    offset = hdr_size

    shstrtab_offset = offset
    offset += len(shstrtab_data)
    offset = (offset + 7) & ~7

    strtab_offset = offset
    offset += len(symstrtab_data)
    offset = (offset + 7) & ~7

    symtab_offset = offset
    offset += len(symtab_data)
    offset = (offset + 7) & ~7

    text_offset = offset
    offset += len(text_data)
    offset = (offset + 7) & ~7

    sh_offset = offset

    num_sections = 4 + len(kernel_names)
    sh_entsize = 64

    def _shdr(
        sh_name,
        sh_type,
        sh_flags,
        sh_addr,
        sh_off,
        sh_size,
        sh_link=0,
        sh_info=0,
        sh_addralign=1,
        sh_entsize_=0,
    ):
        return struct.pack(
            f"{endian}IIQQQQIIQQ",
            sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_off,
            sh_size,
            sh_link,
            sh_info,
            sh_addralign,
            sh_entsize_,
        )

    shdrs = _shdr(0, 0, 0, 0, 0, 0)  # NULL
    shdrs += _shdr(shstr_off[".shstrtab"], 3, 0, 0, shstrtab_offset, len(shstrtab_data))
    shdrs += _shdr(shstr_off[".strtab"], 3, 0, 0, strtab_offset, len(symstrtab_data))
    shdrs += _shdr(
        shstr_off[".symtab"],
        2,
        0,
        0,
        symtab_offset,
        len(symtab_data),
        sh_link=2,
        sh_info=1,
        sh_addralign=8,
        sh_entsize_=24,
    )
    for kn in kernel_names:
        shdrs += _shdr(
            shstr_off[f".text.{kn}"],
            1,
            6,
            0x1000,
            text_offset,
            len(text_data),
            sh_addralign=16,
        )

    elf_hdr = _make_elf_header(
        ei_class=2,
        ei_data=1,
        e_machine=205,
        e_flags=product_family,
        e_shoff=sh_offset,
        e_shentsize=sh_entsize,
        e_shnum=num_sections,
        e_shstrndx=1,
    )

    total = sh_offset + len(shdrs)
    out = bytearray(total)
    out[0 : len(elf_hdr)] = elf_hdr
    out[shstrtab_offset : shstrtab_offset + len(shstrtab_data)] = shstrtab_data
    out[strtab_offset : strtab_offset + len(symstrtab_data)] = symstrtab_data
    out[symtab_offset : symtab_offset + len(symtab_data)] = symtab_data
    out[text_offset : text_offset + len(text_data)] = text_data
    out[sh_offset : sh_offset + len(shdrs)] = shdrs
    return bytes(out)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ze_plugin() -> ZeBinaryIngestPlugin:
    return ZeBinaryIngestPlugin()


@pytest.fixture
def ze_binary_bytes() -> bytes:
    return _make_ze_binary(product_family=0x18, kernel_names=["saxpy"])


@pytest.fixture
def ze_binary_file(ze_binary_bytes: bytes, tmp_path: Path) -> Path:
    p = tmp_path / "saxpy_minimal_synthetic.bin"
    p.write_bytes(ze_binary_bytes)
    return p


# ---------------------------------------------------------------------------
# ZeBinaryIngestPlugin tests
# ---------------------------------------------------------------------------


class TestZeBinaryIngestPlugin:
    """Tests for the ZE Binary ingest plugin."""

    def test_protocol_conformance(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """ZeBinaryIngestPlugin satisfies IngestPlugin protocol."""
        assert isinstance(ze_plugin, IngestPlugin)

    def test_detect_valid_ze_binary(self, ze_plugin: ZeBinaryIngestPlugin, ze_binary_bytes: bytes) -> None:
        """detect() returns True for a valid Intel ZE binary ELF."""
        assert ze_plugin.detect(Path("/fake/test.bin"), ze_binary_bytes) is True

    def test_detect_rejects_nvidia_elf(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """detect() returns False for an NVIDIA CUDA ELF (e_machine=190)."""
        cubin_elf = _make_elf_header(e_machine=190)
        assert ze_plugin.detect(Path("/fake/test.cubin"), cubin_elf) is False

    def test_detect_rejects_x86_elf(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """detect() returns False for an x86_64 ELF."""
        x86_elf = _make_elf_header(e_machine=62)
        assert ze_plugin.detect(Path("/fake/test.elf"), x86_elf) is False

    def test_detect_rejects_short_data(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """detect() returns False for data shorter than the ELF header."""
        assert ze_plugin.detect(Path("/fake/test.bin"), b"\x7fELF") is False

    def test_detect_rejects_non_elf(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """detect() returns False for non-ELF data."""
        assert ze_plugin.detect(Path("/fake/test.bin"), b"NOT AN ELF FILE AT ALL") is False

    def test_detect_32bit_ze_binary(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """detect() works for a 32-bit Intel ZE binary ELF."""
        ze32 = _make_elf_header(ei_class=1, e_machine=205, e_flags=0x18)
        assert ze_plugin.detect(Path("/fake/test.bin"), ze32) is True

    def test_extract_ze_binary(
        self,
        ze_plugin: ZeBinaryIngestPlugin,
        ze_binary_bytes: bytes,
        ze_binary_file: Path,
    ) -> None:
        """extract() yields a single GPUCodeBlob with correct metadata."""
        blobs = list(ze_plugin.extract(ze_binary_file))
        assert len(blobs) == 1

        blob = blobs[0]
        assert isinstance(blob, GPUCodeBlob)
        assert blob.vendor == "intel"
        # Synthesised without a .note.intelgt.compat section, so the target is
        # genuinely unrecoverable. This test is about the blob, not the arch;
        # architecture resolution is covered by
        # test_arch_is_unknown_without_a_note_whatever_e_flags_says and by the
        # real-zebin cases in tests/test_plugin_detection_fixes.py.
        assert blob.target_arch == "unknown"
        assert blob.container_format == "ze_binary"
        assert blob.extraction_method == "ze_binary"
        assert blob.raw_bytes == ze_binary_bytes
        assert blob.source_artifact == ze_binary_file

    def test_extract_parses_kernel_names(self, ze_plugin: ZeBinaryIngestPlugin, tmp_path: Path) -> None:
        """extract() finds kernel names from .text.* sections and symbol table."""
        ze = _make_ze_binary(product_family=0x18, kernel_names=["kernel_a", "kernel_b"])
        ze_file = tmp_path / "multi.bin"
        ze_file.write_bytes(ze)

        blobs = list(ze_plugin.extract(ze_file))
        assert len(blobs) == 1

        blob = blobs[0]
        # Synthesised without a .note.intelgt.compat section, so the target is
        # genuinely unrecoverable. This test is about the blob, not the arch;
        # architecture resolution is covered by
        # test_arch_is_unknown_without_a_note_whatever_e_flags_says and by the
        # real-zebin cases in tests/test_plugin_detection_fixes.py.
        assert blob.target_arch == "unknown"
        assert "kernel_names" in blob.container_metadata
        kernel_names = blob.container_metadata["kernel_names"]
        assert "kernel_a" in kernel_names
        assert "kernel_b" in kernel_names

    def test_arch_is_unknown_without_a_note_whatever_e_flags_says(
        self, ze_plugin: ZeBinaryIngestPlugin, tmp_path: Path
    ) -> None:
        """e_flags carries no product family, so no value of it names an arch.

        This test used to assert the opposite -- that 0x0C meant Gen12, 0x18
        XeHPG and so on -- against zebins synthesised by the same assumption.
        Real IGC output sets e_flags to zero regardless of target, so that
        table reported Tiger Lake, DG2 and Meteor Lake all as Gen9, and being
        consulted first it prevented the sources that do know from running.

        A zebin with no ``.note.intelgt.compat`` and no ``.ze_info`` has no
        recoverable architecture, and saying so is the correct answer.
        """

        for flags in (0x00, 0x0C, 0x18, 0x20, 0x28):
            ze = _make_ze_binary(product_family=flags, kernel_names=["test_kernel"])
            ze_file = tmp_path / f"arch_{flags:02x}.bin"
            ze_file.write_bytes(ze)
            blobs = list(ze_plugin.extract(ze_file))
            assert len(blobs) == 1
            assert blobs[0].target_arch == "unknown", (
                f"e_flags 0x{flags:02x} must not name an architecture; " f"got {blobs[0].target_arch}"
            )

    def test_supported_extensions(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """Plugin declares .bin as a supported extension."""
        assert ".bin" in ze_plugin.supported_extensions

    def test_supported_magic_bytes(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """Plugin declares ELF magic bytes."""
        assert b"\x7fELF" in ze_plugin.supported_magic_bytes

    def test_name(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """Plugin name is 'ze_binary'."""
        assert ze_plugin.name == "ze_binary"

    def test_blob_id_is_sha256(
        self,
        ze_plugin: ZeBinaryIngestPlugin,
        ze_binary_file: Path,
        ze_binary_bytes: bytes,
    ) -> None:
        """GPUCodeBlob.blob_id is a valid SHA-256 hex digest."""
        import hashlib

        blobs = list(ze_plugin.extract(ze_binary_file))
        assert len(blobs) == 1
        expected_id = hashlib.sha256(ze_binary_bytes).hexdigest()
        assert blobs[0].blob_id == expected_id


# ---------------------------------------------------------------------------
# Cross-plugin tests
# ---------------------------------------------------------------------------


class TestZeBinaryCrossPlugin:
    """Cross-plugin tests to ensure ZE binary plugin doesn't conflict."""

    def test_ze_plugin_rejects_cuda_elf(self, ze_plugin: ZeBinaryIngestPlugin) -> None:
        """ZE binary plugin does not claim CUDA ELF data."""
        cubin = _make_elf_header(e_machine=190, e_flags=80)
        assert ze_plugin.detect(Path("/fake/test.cubin"), cubin) is False

    def test_cubin_plugin_rejects_ze_binary(self, ze_binary_bytes: bytes) -> None:
        """Cubin plugin does not claim ZE binary data."""
        from gpu_extract.plugins.cubin import CubinIngestPlugin

        cubin_plugin = CubinIngestPlugin()
        assert cubin_plugin.detect(Path("/fake/test.bin"), ze_binary_bytes) is False
