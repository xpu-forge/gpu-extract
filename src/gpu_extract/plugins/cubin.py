# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for standalone NVIDIA .cubin files.

A cubin is an ELF binary with ``e_machine == 190`` (``EM_CUDA``).  The SM
target version is encoded in the ELF flags field.  Section names like
``.text.<kernel_name>`` identify individual kernels, and ``.nv.info``
sections carry per-kernel metadata (register counts, shared-memory size,
etc.).
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

from gpu_extract import _elf
from gpu_extract._safe import read_slice, u16, u32
from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EM_CUDA = 190

# A cubin is not something to load into memory on the strength of a four-byte
# magic and an e_machine.  ``host_elf``, ``pe_host``, ``macho_host``, ``gsp``
# and ``falcon`` all refuse rather than die; this plugin used to call
# ``read_bytes()`` bare, so a 3 GiB sparse EM_CUDA file raised ``MemoryError``
# -- which is not an ``ExtractError``, so it escaped ``extract_blobs()`` and
# ended the caller's directory sweep on the first bad file.
_MAX_CUBIN_BYTES = 2 * 1024 * 1024 * 1024

# ELF identification constants
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1  # little-endian
ELFDATA2MSB = 2  # big-endian

# ELF section header types
SHT_SYMTAB = 2
SHT_STRTAB = 3

# ELF symbol binding / type (from st_info byte)
STT_FUNC = 2
STB_GLOBAL = 1

# .nv.info attribute IDs (subset)
EIATTR_REGCOUNT = 0x1704
EIATTR_MAX_STACK_SIZE = 0x0523
EIATTR_MIN_STACK_SIZE = 0x0212
EIATTR_S2RCTAID_INSTR_OFFSETS = 0x1D04
EIATTR_PARAM_CBANK = 0x0A04
EIATTR_CBANK_PARAM_SIZE = 0x1903
EIATTR_MAXREG_COUNT = 0x1B03
EIATTR_EXIT_INSTR_OFFSETS = 0x1C04
EIATTR_SHARED_MEMORY_SIZE = 0x0804  # not officially documented, varies


def _section_bytes(data: bytes, sec: dict[str, Any]) -> bytes:
    """Return a section's contents, clamped to what *data* actually holds.

    ``sh_offset`` and ``sh_size`` come out of the file being parsed, so the
    product can name any range at all.  Slicing clamps rather than raising,
    which is what a truncated-but-readable object file deserves; the point of
    saying so here is that every caller gets the same clamp.
    """
    offset = max(0, sec["sh_offset"])
    size = max(0, sec["sh_size"])
    return data[offset : offset + size]


class CubinIngestPlugin:
    """Ingest plugin for standalone ``.cubin`` files (CUDA ELF binaries)."""

    name: str = "cubin"
    supported_extensions: set[str] = {".cubin"}
    supported_magic_bytes: list[bytes] = [b"\x7fELF"]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if *content_head* looks like a CUDA ELF."""
        if len(content_head) < 20:
            return False
        # Check ELF magic
        if content_head[:4] != b"\x7fELF":
            return False
        # e_machine is at offset 18 in the ELF header (always 2 bytes)
        # Determine endianness from EI_DATA (byte 5)
        ei_data = content_head[5]
        endian = "<" if ei_data == ELFDATA2LSB else ">"
        return bool(u16(content_head, 18, endian, "cubin e_machine") == EM_CUDA)

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Read a cubin file and yield a single :class:`GPUCodeBlob`."""
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Failed to stat cubin file {source_path}: {exc}") from exc
        if size > _MAX_CUBIN_BYTES:
            raise ExtractError(f"Cubin {source_path} is {size} bytes, past the {_MAX_CUBIN_BYTES}-byte cap")

        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read cubin file {source_path}: {exc}") from exc
        except MemoryError as exc:
            # A sparse file is a few kilobytes on disk and gigabytes in memory.
            # MemoryError is not an ExtractError, so letting it out ends the
            # caller's whole sweep rather than skipping one bad file.
            raise ExtractError(f"Cubin {source_path} does not fit in memory") from exc

        if len(raw) < 20:
            raise ExtractError(f"File too small to be a valid cubin: {source_path}")

        sm_version, arch_variant = self._parse_sm_version(raw)
        if sm_version:
            target_arch = f"sm_{sm_version}{arch_variant}"
        else:
            target_arch = "unknown"

        metadata = self._parse_metadata(raw)

        yield GPUCodeBlob.from_bytes(
            raw,
            vendor="nvidia",
            target_arch=target_arch,
            container_format="cubin",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method="cubin",
            container_metadata=metadata,
        )

    # ------------------------------------------------------------------
    # ELF header parsing helpers
    # ------------------------------------------------------------------

    def _parse_sm_version(self, data: bytes) -> tuple[int, str]:
        """Extract SM version + arch-variant suffix from ELF flags.

        Returns ``(sm, suffix)`` where ``sm`` is the SM version as an
        integer (e.g. 80 for sm_80, 100 for sm_100) and ``suffix`` is
        the optional ``"a"`` arch-variant flag (e.g. sm_90a, sm_120a).

        Two e_flags layouts exist:

        * **Legacy (Maxwell..Hopper)**: SM version × 1 in the low byte.
          ``e_flags & 0xff`` directly yields 50/52/60/61/70/75/80/86/89/90.
          The ``a`` suffix is encoded in bits[15:8] (`0x0d` for sm_90a).

        * **Blackwell+ (sm_100/sm_101/sm_120 and arch variants)**: low
          byte holds a format-v2 marker (``0x02`` = base, ``0x0a`` =
          base | arch-variant flag) and the SM version moves to
          bits[15:8].  Concretely::

              sm_100   e_flags=0x06006402  low=0x02  sm@[15:8]=0x64=100
              sm_120   e_flags=0x06007802  low=0x02  sm@[15:8]=0x78=120
              sm_120a  e_flags=0x0600780a  low=0x0a  sm@[15:8]=0x78=120

        Without this branch the parser reads the low byte for Blackwell
        cubins and returns nonsensical ``sm_2`` / ``sm_10`` labels.
        """
        ei_class, endian, _ = _elf.elf_params(data)
        # e_flags sits at 48 in a 64-bit header and 36 in a 32-bit one.
        offset = 48 if ei_class == ELFCLASS64 else 36
        try:
            flags = u32(data, offset, endian, "cubin e_flags")
        except ExtractError:
            return 0, ""

        low_byte = flags & 0xFF
        # Blackwell-era format marker is exactly 0x02 (base) or 0x0a
        # (arch variant).  Legacy layouts hold the SM version itself in
        # the low byte (which is always >= 0x32 = 50 in practice), so a
        # strict equality check distinguishes the two without false-
        # firing on numerically similar legacy values (e.g. sm_90a has
        # low_byte 0x5a — bit 0x02 is set, but the layout is legacy).
        if low_byte in (0x02, 0x0A):
            sm = (flags >> 8) & 0xFF
            suffix = "a" if low_byte == 0x0A else ""
            return sm, suffix
        # Legacy layout: SM in the low byte; arch variant encoded by
        # bits[15:8] = 0x0d (observed on Hopper sm_90a).
        sm = low_byte
        suffix = "a" if ((flags >> 8) & 0xFF) == 0x0D else ""
        return sm, suffix

    def _parse_nv_info(self, data: bytes, sec: dict[str, Any], endian: str) -> dict[str, Any]:
        """Parse a .nv.info section for kernel metadata attributes.

        The .nv.info format consists of a sequence of attribute entries:
            - 2-byte attribute ID
            - 2-byte attribute size
            - variable-length payload

        Returns a dict of parsed attributes.
        """
        info: dict[str, Any] = {}
        sec_data = _section_bytes(data, sec)
        pos = 0

        while pos + 4 <= len(sec_data):
            attr_id = u16(sec_data, pos, endian, ".nv.info attribute id")
            attr_sz = u16(sec_data, pos + 2, endian, ".nv.info attribute size")
            pos += 4

            if pos + attr_sz > len(sec_data):
                break

            payload = read_slice(sec_data, pos, attr_sz, ".nv.info attribute payload")

            if attr_id == EIATTR_REGCOUNT and attr_sz >= 4:
                info["register_count"] = u32(payload, 0, endian, "EIATTR_REGCOUNT")
            elif attr_id == EIATTR_MAXREG_COUNT and attr_sz >= 4:
                info["max_register_count"] = u32(payload, 0, endian, "EIATTR_MAXREG_COUNT")
            elif attr_id == EIATTR_CBANK_PARAM_SIZE and attr_sz >= 4:
                info["param_cbank_size"] = u32(payload, 0, endian, "EIATTR_CBANK_PARAM_SIZE")
            elif attr_id == EIATTR_MAX_STACK_SIZE and attr_sz >= 4:
                info["max_stack_size"] = u32(payload, 0, endian, "EIATTR_MAX_STACK_SIZE")

            # Advance past payload, aligned to 4 bytes
            pos += (attr_sz + 3) & ~3

        return info

    def _parse_metadata(self, data: bytes) -> dict[str, Any]:
        """Parse ELF sections to extract kernel names and metadata.

        Looks for:
        - ``.text.<name>`` sections (kernel code)
        - Symbol table entries of type FUNC
        - ``.nv.info`` / ``.nv.info.<name>`` sections (register usage, etc.)
        """
        metadata: dict[str, Any] = {}

        try:
            hdr = _elf.parse_elf_header(data)
        except (ExtractError, struct.error, IndexError):
            logger.debug("Failed to parse ELF header for metadata extraction")
            return metadata

        if "e_shoff" not in hdr:
            return metadata

        endian = hdr["endian"]
        ei_class = hdr["ei_class"]

        try:
            sections = _elf.parse_section_headers(data, hdr)
        except (ExtractError, struct.error, IndexError):
            logger.debug("Failed to parse section headers")
            return metadata

        if not sections:
            return metadata

        _elf.resolve_section_names(data, sections, hdr.get("e_shstrndx", 0))

        metadata["e_flags"] = hdr.get("e_flags", 0)

        # Collect kernel names from .text.* sections
        kernel_names: list[str] = []
        section_info: list[dict[str, Any]] = []
        for sec in sections:
            name = sec.get("name", "")
            if name.startswith(".text.") and sec["sh_size"] > 0:
                kernel_name = name[len(".text.") :]
                if kernel_name:
                    kernel_names.append(kernel_name)
            section_info.append(
                {
                    "name": name,
                    "type": sec["sh_type"],
                    "offset": sec["sh_offset"],
                    "size": sec["sh_size"],
                }
            )

        metadata["sections"] = section_info

        # Parse symbol table for function symbols
        symtab_sec = None
        strtab_sec = None
        for sec in sections:
            if sec["sh_type"] == SHT_SYMTAB:
                symtab_sec = sec
            if sec.get("name", "") == ".strtab" and sec["sh_type"] == SHT_STRTAB:
                strtab_sec = sec

        func_symbols: list[str] = []
        if symtab_sec is not None:
            # Find the associated string table
            if strtab_sec is None and symtab_sec["sh_link"] < len(sections):
                strtab_sec = sections[symtab_sec["sh_link"]]

            if strtab_sec is not None:
                try:
                    symbols = _elf.parse_symbol_table(data, symtab_sec, strtab_sec, endian, ei_class)
                    for sym in symbols:
                        if sym["type"] == STT_FUNC and sym["name"]:
                            func_symbols.append(sym["name"])
                except (ExtractError, struct.error, IndexError):
                    logger.debug("Failed to parse symbol table")

        # Merge kernel names: prefer symbol table but include section-based
        all_kernels = list(dict.fromkeys(kernel_names + func_symbols))
        metadata["kernel_names"] = all_kernels

        # Parse .nv.info sections for per-kernel metadata
        nv_info_data: dict[str, Any] = {}
        for sec in sections:
            name = sec.get("name", "")
            if name == ".nv.info" or name.startswith(".nv.info."):
                try:
                    parsed = self._parse_nv_info(data, sec, endian)
                    if parsed:
                        kernel_key = name[len(".nv.info.") :] if name.startswith(".nv.info.") else "__global__"
                        nv_info_data[kernel_key] = parsed
                except (ExtractError, struct.error, IndexError):
                    logger.debug("Failed to parse {} section", name)

        if nv_info_data:
            metadata["nv_info"] = nv_info_data

        return metadata
