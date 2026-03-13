# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the AMD offload ingest plugin.

Tests construct minimal AMD GPU code object ELF binaries using struct
to exercise detection and extraction logic without needing real GPU binaries.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from gpu_extract.base import IngestPlugin
from gpu_extract.plugins.amd_offload import AmdOffloadIngestPlugin
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_elf_header(
    ei_class: int = 2,
    ei_data: int = 1,
    e_machine: int = 224,  # EM_AMDGPU
    e_flags: int = 0x41,  # gfx1100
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def amd_plugin() -> AmdOffloadIngestPlugin:
    return AmdOffloadIngestPlugin()


# ---------------------------------------------------------------------------
# AmdOffloadIngestPlugin detection tests
# ---------------------------------------------------------------------------


class TestAmdOffloadDetection:
    """Tests for AmdOffloadIngestPlugin.detect()."""

    def test_protocol_conformance(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """AmdOffloadIngestPlugin satisfies IngestPlugin protocol."""
        assert isinstance(amd_plugin, IngestPlugin)

    def test_detect_valid_amd_code_object(self, amd_plugin: AmdOffloadIngestPlugin, amd_co_bytes: bytes) -> None:
        """detect() returns True for a valid AMD code object."""
        assert amd_plugin.detect(Path("/fake/test.co"), amd_co_bytes) is True

    def test_detect_minimal_amd_elf(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """detect() returns True for a minimal AMD GPU ELF header."""
        header = _make_elf_header(e_machine=224, e_flags=0x41)
        assert amd_plugin.detect(Path("/fake/test.co"), header) is True

    def test_detect_rejects_nvidia_elf(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """detect() returns False for a CUDA ELF (e_machine=190)."""
        cubin_header = _make_elf_header(e_machine=190, e_flags=80)
        assert amd_plugin.detect(Path("/fake/test.cubin"), cubin_header) is False

    def test_detect_rejects_x86_elf(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """detect() returns False for a plain x86_64 ELF."""
        x86_header = _make_elf_header(e_machine=62, e_flags=0)
        assert amd_plugin.detect(Path("/fake/test.elf"), x86_header) is False

    def test_detect_rejects_short_data(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """detect() returns False for data shorter than ELF header."""
        assert amd_plugin.detect(Path("/fake/test.co"), b"\x7fELF") is False

    def test_detect_rejects_non_elf(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """detect() returns False for non-ELF data."""
        assert amd_plugin.detect(Path("/fake/test.co"), b"NOT AN ELF FILE AT ALL") is False

    def test_detect_various_gfx_targets(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """detect() works for different GFX target machine values."""
        for mach in (0x42, 0x46, 0x48, 0x36, 0x41):
            header = _make_elf_header(e_machine=224, e_flags=mach)
            assert amd_plugin.detect(Path("/fake/test.co"), header) is True

    def test_detect_hip_fatbin_host_elf(self, amd_plugin: AmdOffloadIngestPlugin, tmp_path: Path) -> None:
        """detect() returns True for a host ELF carrying a .hip_fatbin section.

        This used to plant the literal ``.hip_fatbin`` in the first hundred
        bytes and assert that a substring search found it.  ELF does not put
        section names there -- they live in ``.shstrtab``, which the linker
        places near the end of the file -- so the test passed on a shape no
        linker produces while every real ROCm host binary went undetected.
        The ELF built here has its names where a linker puts them.
        """
        from tests.test_plugin_detection_fixes import build_host_elf

        path = tmp_path / "host.elf"
        path.write_bytes(build_host_elf([(".hip_fatbin", b"\x00" * 256)]))
        head = path.open("rb").read(1024)
        assert b".hip_fatbin" not in head
        assert amd_plugin.detect(path, head) is True


# ---------------------------------------------------------------------------
# AmdOffloadIngestPlugin extraction tests
# ---------------------------------------------------------------------------


class TestAmdOffloadExtraction:
    """Tests for AmdOffloadIngestPlugin.extract()."""

    def test_extract_code_object(self, amd_plugin: AmdOffloadIngestPlugin, amd_co_bytes: bytes, tmp_path: Path) -> None:
        """extract() yields a single GPUCodeBlob from a standalone code object."""
        co_file = tmp_path / "test.co"
        co_file.write_bytes(amd_co_bytes)

        blobs = list(amd_plugin.extract(co_file))
        assert len(blobs) == 1

        blob = blobs[0]
        assert isinstance(blob, GPUCodeBlob)
        assert blob.vendor == "amd"
        assert blob.target_arch == "gfx1100"
        assert blob.container_format == "amdgpu_co"
        assert blob.extraction_method == "amd_offload"
        assert blob.raw_bytes == amd_co_bytes
        assert blob.source_artifact == co_file

    def test_extract_parses_kernel_names(self, amd_plugin: AmdOffloadIngestPlugin, tmp_path: Path) -> None:
        """extract() finds kernel names from the symbol table."""
        from tests.conftest import make_amd_code_object

        co = make_amd_code_object(gfx_target_mach=0x41, kernel_names=["kernel_a", "kernel_b"])
        co_file = tmp_path / "multi.co"
        co_file.write_bytes(co)

        blobs = list(amd_plugin.extract(co_file))
        assert len(blobs) == 1

        blob = blobs[0]
        assert blob.target_arch == "gfx1100"
        kernel_names = blob.container_metadata.get("kernel_names", [])
        assert "kernel_a" in kernel_names
        assert "kernel_b" in kernel_names

    def test_extract_gfx_target_variants(self, amd_plugin: AmdOffloadIngestPlugin, tmp_path: Path) -> None:
        """GFX target is correctly parsed from various ELF flags."""
        from tests.conftest import make_amd_code_object

        # These values are read off real code objects whose filename names their
        # own target -- see tests/test_mach_table.py, which pins the whole table
        # against the corpus. Three of the five cases here used to assert the
        # old table's values (0x42 as gfx900, 0x46 as gfx908, 0x48 as gfx90a),
        # so this test was holding the bug in place rather than catching it:
        # 0x42 is gfx1013 and 0x46 is gfx1101, both RDNA3.
        targets = {
            0x2C: "gfx900",
            0x30: "gfx908",
            0x3F: "gfx90a",
            0x36: "gfx1030",
            0x41: "gfx1100",
        }
        for mach, expected_target in targets.items():
            co = make_amd_code_object(gfx_target_mach=mach)
            co_file = tmp_path / f"{expected_target}.co"
            co_file.write_bytes(co)
            blobs = list(amd_plugin.extract(co_file))
            assert blobs[0].target_arch == expected_target, f"Expected {expected_target}"

    def test_extract_metadata_contains_e_flags(
        self, amd_plugin: AmdOffloadIngestPlugin, amd_co_bytes: bytes, tmp_path: Path
    ) -> None:
        """Metadata includes e_flags field."""
        co_file = tmp_path / "test.co"
        co_file.write_bytes(amd_co_bytes)
        blobs = list(amd_plugin.extract(co_file))
        assert blobs[0].container_metadata.get("e_flags") == 0x41

    def test_extract_metadata_contains_sections(
        self, amd_plugin: AmdOffloadIngestPlugin, amd_co_bytes: bytes, tmp_path: Path
    ) -> None:
        """Metadata includes section information."""
        co_file = tmp_path / "test.co"
        co_file.write_bytes(amd_co_bytes)
        blobs = list(amd_plugin.extract(co_file))
        sections = blobs[0].container_metadata.get("sections", [])
        section_names = [s["name"] for s in sections]
        assert ".text" in section_names

    def test_supported_extensions(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """Plugin declares .co as a supported extension."""
        assert ".co" in amd_plugin.supported_extensions

    def test_supported_magic_bytes(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """Plugin declares ELF magic bytes."""
        assert b"\x7fELF" in amd_plugin.supported_magic_bytes

    def test_plugin_name(self, amd_plugin: AmdOffloadIngestPlugin) -> None:
        """Plugin has the expected name."""
        assert amd_plugin.name == "amd_offload"

    def test_blob_ids_are_sha256(self, amd_plugin: AmdOffloadIngestPlugin, amd_co_bytes: bytes, tmp_path: Path) -> None:
        """GPUCodeBlob.blob_id is a valid SHA-256 hex digest."""
        import hashlib

        co_file = tmp_path / "test.co"
        co_file.write_bytes(amd_co_bytes)
        blobs = list(amd_plugin.extract(co_file))
        assert len(blobs) == 1
        expected_id = hashlib.sha256(amd_co_bytes).hexdigest()
        assert blobs[0].blob_id == expected_id
