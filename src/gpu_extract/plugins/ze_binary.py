# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for Intel ZE Binary (Level Zero) ELF files.

A ZE Binary is an ELF with ``e_machine == 205`` (``EM_INTELGT``).  The
target GPU is named in the ``.note.intelgt.compat`` note section, and
optional ``.ze_info`` YAML sections carry per-kernel metadata (SIMD width,
GRF count, SLM size, kernel arguments, etc.).

The architecture used to be read out of ``e_flags``, on the assumption that
its low byte held an IGC ``PRODUCT_FAMILY`` id.  It does not: ``e_flags`` in
a zebin carries the generator id and the min/max hardware revision, and IGC
leaves it zero.  Every real zebin therefore hit the table's ``0x00`` entry
and came back ``"Gen9"`` -- Tiger Lake, DG2 and Meteor Lake alike -- and the
``.ze_info`` fallback below could never run, because the direct lookup had
already succeeded.  What made that survive review is worth stating plainly:
the one fixture the mapping was checked against was a 608-byte synthetic
built to match the mapping, so the table was validated against itself.

The architecture now comes from where IGC actually writes it, in descending
order of precision:

1. ``.note.intelgt.compat`` -- ``PRODUCT_CONFIG`` (the GMD id:
   architecture.release.revision), then ``GFXCORE_FAMILY``, then
   ``PRODUCT_FAMILY``.
2. ``.ze_info`` text, for a zebin built without the note.
3. ``e_flags``, kept only for the synthetic shapes that predate the note
   and never for a product family of zero.

Nothing left resolves to a guess: the answer is ``"unknown"``.

This plugin also detects oneAPI offload bundles embedded in host ELFs.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

from gpu_extract import _elf, _sections
from gpu_extract._safe import Budget, DisjointRanges, u16
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_offload import iter_elf_notes
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EM_INTELGT = 205

# ELF identification constants
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1  # little-endian
ELFDATA2MSB = 2  # big-endian

# ELF section header types
SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_NOTE = 7
SHT_ZEBIN_ZEINFO = 0xFF000011  # ZE Binary .ze_info section type

# ELF symbol binding / type (from st_info byte)
STT_FUNC = 2
STB_GLOBAL = 1

# ---------------------------------------------------------------------------
# .note.intelgt.compat
# ---------------------------------------------------------------------------

# The note section IGC writes the target into, and the owner string on every
# entry in it.
INTELGT_NOTE_SECTION = ".note.intelgt.compat"
INTELGT_NOTE_OWNER = "IntelGT"

# IntelGT note types (intel-graphics-compiler, ZEELFObjectBuilder).
NT_INTELGT_PRODUCT_FAMILY = 1
NT_INTELGT_GFXCORE_FAMILY = 2
NT_INTELGT_TARGET_METADATA = 3
NT_INTELGT_ZEBIN_VERSION = 4
NT_INTELGT_VISA_ABI_VERSION = 5
NT_INTELGT_PRODUCT_CONFIG = 6

# PRODUCT_CONFIG is a GFX_GMD_ID: revision in bits 0-5, release in bits
# 14-21, architecture in bits 22-31.  It is the most precise of the three
# target notes and the only one that separates Meteor Lake's Xe-LPG from
# DG2's Xe-HPG -- IGC gives both the same GFXCORE_FAMILY.
_GMD_REVISION_MASK = 0x3F
_GMD_RELEASE_SHIFT = 14
_GMD_RELEASE_MASK = 0xFF
_GMD_ARCH_SHIFT = 22

# (architecture, first release, last release) -> name.  Releases within one
# architecture are contiguous ranges: 12.0 Xe-LP, 12.10 Xe-HP, 12.5x Xe-HPG,
# 12.6x Xe-HPC, 12.7x Xe-LPG.
_ARCH_FROM_GMD: list[tuple[int, int, int, str]] = [
    (9, 0, 255, "Gen9"),
    (11, 0, 255, "Gen11"),
    (12, 0, 9, "Gen12"),
    (12, 10, 49, "XeHP"),
    (12, 50, 59, "XeHPG"),
    (12, 60, 69, "XeHPC"),
    (12, 70, 79, "XeLPG"),
    (20, 0, 255, "Xe2"),
    (30, 0, 255, "Xe3"),
]

# GFXCORE_FAMILY values (igfxfmid.h ``GFXCORE_FAMILY``).  Coarser than the
# GMD id -- Meteor Lake reports XE_HPG_CORE like DG2 does -- so it is only
# consulted when PRODUCT_CONFIG is absent.
_ARCH_FROM_GFXCORE: dict[int, str] = {
    12: "Gen9",  # IGFX_GEN9_CORE
    15: "Gen11",  # IGFX_GEN11_CORE
    16: "Gen11",  # IGFX_GEN11LP_CORE
    17: "Gen12",  # IGFX_GEN12_CORE
    18: "Gen12",  # IGFX_GEN12LP_CORE
    0x0C05: "XeHP",  # IGFX_XE_HP_CORE
    0x0C07: "XeHPG",  # IGFX_XE_HPG_CORE
    0x0C08: "XeHPC",  # IGFX_XE_HPC_CORE
    0x0C09: "Xe2",  # IGFX_XE2_LPG_CORE
    0x0C0A: "Xe2",  # IGFX_XE2_HPG_CORE
    0x0C0B: "Xe3",  # IGFX_XE3_CORE
}

# PRODUCT_FAMILY values (igfxfmid.h ``PRODUCT_FAMILY``).  Only the entries
# read off a real binary are listed; a family that is not here yields no
# answer rather than a nearby one.
_ARCH_FROM_INTELGT_PRODUCT_FAMILY: dict[int, str] = {
    29: "Gen12",  # IGFX_TIGERLAKE_LP
    1210: "Gen12",  # IGFX_DG1
    1250: "XeHP",  # IGFX_XE_HP_SDV
    1270: "XeHPG",  # IGFX_DG2
    1271: "XeHPC",  # IGFX_PVC
    1272: "XeLPG",  # IGFX_METEORLAKE
    1273: "XeLPG",  # IGFX_ARROWLAKE
    1274: "Xe2",  # IGFX_BMG
    1275: "Xe2",  # IGFX_LUNARLAKE
}


# ---------------------------------------------------------------------------
#: Sections an oneAPI/SYCL host ELF uses to carry device code. Taken from
#: the shared table so this cannot drift from the three host plugins.
_HOST_OFFLOAD_SECTIONS = frozenset(name for name in _sections.elf_names() if "intel" in name or "sycl" in name)

#: Same ceiling the AMD host-ELF detector uses.
_MAX_HOST_ELF_BYTES = 2 * 1024 * 1024 * 1024

#: And the same ceiling on what ``extract`` will read in.  This plugin used to
#: call ``read_bytes()`` bare, so a sparse ELF raised ``MemoryError`` -- not an
#: ``ExtractError``, so it escaped and ended the caller's directory sweep.
_MAX_ZE_BINARY_BYTES = _MAX_HOST_ELF_BYTES

# oneAPI offload bundle magic (appears in host ELF sections)
ONEAPI_OFFLOAD_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"

# ``.ze_info`` counts are small: SIMD width, GRF count, SLM bytes. Nineteen
# digits covers any 64-bit value and keeps the conversion away from CPython's
# 4300-digit ceiling on int-from-string.
_MAX_INT_DIGITS = 19


def _parse_small_int(value: str) -> int | None:
    """Return *value* as a decimal int, or ``None`` if it is not plainly one.

    ``str.isdigit()`` is true for characters ``int()`` rejects -- superscripts
    such as ``\u00b2``, and every other Unicode digit form -- so the guard it
    used to stand behind let ValueError through. Python 3.11+ also refuses to
    convert a decimal string longer than 4300 digits, which the same guard
    happily waved past.
    """
    if not value or len(value) > _MAX_INT_DIGITS:
        return None
    if not all("0" <= ch <= "9" for ch in value):
        return None
    return int(value)


def _parse_intelgt_note(data: bytes, sections: list[dict[str, Any]]) -> dict[str, Any]:
    """Decode ``.note.intelgt.compat`` into its named target fields.

    Returns whichever of ``product_family``, ``gfxcore_family``,
    ``target_metadata``, ``zebin_version``, ``visa_abi_version`` and
    ``product_config`` the note carries, plus ``product_config_gmd`` as the
    ``"12.70.4"`` form when a config is present.  An absent or unreadable
    note yields an empty dict; this is provenance, not a reason to fail.
    """
    out: dict[str, Any] = {}
    for sec in sections:
        if sec.get("name") != INTELGT_NOTE_SECTION or sec.get("sh_type") != SHT_NOTE:
            continue
        note_bytes = data[sec["sh_offset"] : sec["sh_offset"] + sec["sh_size"]]
        for owner, note_type, desc in iter_elf_notes(note_bytes):
            if owner != INTELGT_NOTE_OWNER or len(desc) < 4:
                continue
            if note_type == NT_INTELGT_ZEBIN_VERSION:
                out["zebin_version"] = desc.rstrip(b"\x00").decode("ascii", errors="replace")
                continue
            value = int.from_bytes(desc[:4], "little")
            if note_type == NT_INTELGT_PRODUCT_FAMILY:
                out["product_family"] = value
            elif note_type == NT_INTELGT_GFXCORE_FAMILY:
                out["gfxcore_family"] = value
            elif note_type == NT_INTELGT_TARGET_METADATA:
                out["target_metadata"] = value
            elif note_type == NT_INTELGT_VISA_ABI_VERSION:
                out["visa_abi_version"] = value
            elif note_type == NT_INTELGT_PRODUCT_CONFIG:
                out["product_config"] = value
                out["product_config_gmd"] = "{}.{}.{}".format(*_split_gmd_id(value))
    return out


def _split_gmd_id(product_config: int) -> tuple[int, int, int]:
    """Split a ``GFX_GMD_ID`` into ``(architecture, release, revision)``."""
    architecture = product_config >> _GMD_ARCH_SHIFT
    release = (product_config >> _GMD_RELEASE_SHIFT) & _GMD_RELEASE_MASK
    revision = product_config & _GMD_REVISION_MASK
    return architecture, release, revision


def _arch_from_gmd_id(product_config: int) -> str | None:
    """Name the architecture a ``GFX_GMD_ID`` describes, or ``None``."""
    architecture, release, _revision = _split_gmd_id(product_config)
    for arch, first, last, name in _ARCH_FROM_GMD:
        if architecture == arch and first <= release <= last:
            return name
    return None


def _arch_from_intelgt_note(data: bytes, sections: list[dict[str, Any]]) -> str | None:
    """Name the target from ``.note.intelgt.compat``, or ``None``.

    ``PRODUCT_CONFIG`` first: it is the only one of the three that tells
    Meteor Lake's Xe-LPG apart from DG2's Xe-HPG, since IGC stamps both with
    ``IGFX_XE_HPG_CORE``.
    """
    note = _parse_intelgt_note(data, sections)
    if not note:
        return None

    product_config = note.get("product_config")
    if isinstance(product_config, int):
        arch = _arch_from_gmd_id(product_config)
        if arch:
            return arch

    gfxcore = note.get("gfxcore_family")
    if isinstance(gfxcore, int):
        arch = _ARCH_FROM_GFXCORE.get(gfxcore)
        if arch:
            return arch

    family = note.get("product_family")
    if isinstance(family, int):
        return _ARCH_FROM_INTELGT_PRODUCT_FAMILY.get(family)

    return None


class ZeBinaryIngestPlugin:
    """Ingest plugin for Intel ZE Binary (Level Zero) ELF files."""

    name: str = "ze_binary"
    # ``.spv`` was listed here and could never be reached: detect() requires
    # ELF magic, and a SPIR-V module starts 0x07230203.  It belongs to the
    # spirv plugin, which claims it.
    supported_extensions: set[str] = {".bin", ""}
    supported_magic_bytes: list[bytes] = [b"\x7fELF"]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if *content_head* looks like an Intel GPU ELF."""
        if len(content_head) < 20:
            return False
        if content_head[:4] != b"\x7fELF":
            return False
        # e_machine at offset 18 (always 2 bytes)
        ei_data = content_head[5]
        endian = "<" if ei_data == ELFDATA2LSB else ">"
        try:
            e_machine = u16(content_head, 18, endian, "ZE binary e_machine")
        except ExtractError:
            return False
        if e_machine == EM_INTELGT:
            return True

        # Otherwise this may be a host ELF with device code linked into a
        # section. Looking for the bundle magic inside content_head does not
        # work: an ELF keeps its section contents wherever the linker put them,
        # usually far past the first kilobyte, so a head scan finds the magic
        # only in files small enough not to need it. That is the same defect
        # that left real ROCm host binaries undetected by every plugin. Walk
        # the section header table instead.
        return self._host_elf_has_offload_section(source_path)

    def _host_elf_has_offload_section(self, source_path: Path) -> bool:
        """Look for an offload section by reading the ELF's own section table."""

        try:
            size = source_path.stat().st_size
        except OSError as exc:
            logger.warning("ze_binary: cannot stat {}: {}", source_path, exc)
            return False
        if size > _MAX_HOST_ELF_BYTES:
            logger.warning(
                "ze_binary: {} is {} bytes, past the {}-byte cap; not scanning it",
                source_path,
                size,
                _MAX_HOST_ELF_BYTES,
            )
            return False

        try:
            with source_path.open("rb") as fh:
                _hdr, sections = _elf.read_sections_from_file(fh, size)
        except ExtractError as exc:
            # A section table we cannot read is an internal failure, not a
            # negative match. Saying "no GPU code here" would hide it.
            logger.warning("ze_binary: {} has an unreadable section table: {}", source_path, exc)
            return False
        except OSError as exc:
            logger.warning("ze_binary: read failed for {}: {}", source_path, exc)
            return False

        return any(sec["name"] in _HOST_OFFLOAD_SECTIONS for sec in sections)

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Read a ZE binary file and yield :class:`GPUCodeBlob` instances."""
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Failed to stat ZE binary file {source_path}: {exc}") from exc
        if size > _MAX_ZE_BINARY_BYTES:
            raise ExtractError(f"ZE binary {source_path} is {size} bytes, past the {_MAX_ZE_BINARY_BYTES}-byte cap")

        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read ZE binary file {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"ZE binary {source_path} does not fit in memory") from exc

        if len(raw) < 20:
            raise ExtractError(f"File too small to be a valid ZE binary: {source_path}")

        # Check if this is a direct EM_INTELGT ELF
        ei_data = raw[5]
        endian = "<" if ei_data == ELFDATA2LSB else ">"
        e_machine = u16(raw, 18, endian, "ZE binary e_machine")

        if e_machine == EM_INTELGT:
            yield from self._extract_ze_binary(raw, source_path)
        else:
            # Try extracting from oneAPI offload bundle
            yield from self._extract_oneapi_offload(raw, source_path)

    # ------------------------------------------------------------------
    # ZE Binary extraction
    # ------------------------------------------------------------------

    def _extract_ze_binary(self, raw: bytes, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Extract a single GPUCodeBlob from a ZE binary ELF."""
        target_arch = self._detect_arch(raw)
        metadata = self._parse_metadata(raw)

        yield GPUCodeBlob.from_bytes(
            raw,
            vendor="intel",
            target_arch=target_arch,
            container_format="ze_binary",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method="ze_binary",
            container_metadata=metadata,
        )

    def _extract_oneapi_offload(self, raw: bytes, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Scan a host ELF for embedded oneAPI offload bundles containing
        Intel GPU device images.

        Bounded by :class:`~gpu_extract._safe.Budget` and
        :class:`~gpu_extract._safe.DisjointRanges`, which this plugin was not
        using at all.  A section header names an arbitrary ``(sh_offset,
        sh_size)`` and ``e_shnum`` is 16-bit, so a host ELF may declare tens of
        thousands of offload sections that all point at the same zebin: 4,500
        of them over one 1 MiB payload turned a 1.3 MiB input into 4.7 GB of
        identical blobs, an amplification of 3,530x, in three seconds.  Two
        payloads carved out of one container describe distinct regions of it,
        so the second claim on a region is malformed rather than merely
        wasteful, and the running total is budgeted against the input besides.
        """
        # Parse host ELF section headers to find offload sections
        try:
            hdr = _elf.parse_elf_header(raw)
        except (ExtractError, struct.error, IndexError):
            return

        if "e_shoff" not in hdr:
            return

        try:
            sections = _elf.parse_section_headers(raw, hdr)
        except (ExtractError, struct.error, IndexError):
            return

        if not sections:
            return

        _elf.resolve_section_names(raw, sections, hdr.get("e_shstrndx", 0))

        budget = Budget(len(raw), what=f"oneAPI host ELF {source_path.name}")
        claimed = DisjointRanges()

        for sec in sections:
            budget.step()
            name = sec.get("name", "")
            # Look for sections containing offload bundles or embedded ZE binaries.
            # The icpx/dpcpp toolchain emits a handful of section families
            # depending on the offload model:
            #   .omp_offloading*            OpenMP target offload payload
            #   __CLANG_OFFLOAD_BUNDLE__*   clang fat-binary container
            #   .sycl_offload*              SYCL offload entry table
            #   .intel.gpu*                 Intel GPU-native blobs
            #   __sycl_offload_entries      SYCL entry-point table (icpx >=2024)
            #   __intel_offload             generic Intel offload marker
            if not (
                name.startswith(".omp_offloading")
                or name.startswith("__CLANG_OFFLOAD")
                or name.startswith(".sycl_offload")
                or name.startswith(".intel.gpu")
                or name.startswith("__sycl_offload_entries")
                or name.startswith("__intel_offload")
            ):
                continue

            sec_offset = sec["sh_offset"]
            sec_size = sec["sh_size"]
            if sec_offset < 0 or sec_size < 0 or sec_offset + sec_size > len(raw):
                continue
            if sec_size < 20:
                continue

            # Read the machine type in place. Carving the section out first
            # meant copying it for every candidate, including the ones that
            # turn out not to be device code at all.
            if raw[sec_offset : sec_offset + 4] != b"\x7fELF":
                continue
            try:
                e_mach = u16(raw, sec_offset + 18, "<", "embedded zebin e_machine")
            except ExtractError:
                continue
            if e_mach != EM_INTELGT:
                continue

            # Claim the region before carving it, so a table whose sections
            # all name the same bytes is refused rather than emitted N times.
            claimed.claim(sec_offset, sec_size, f"oneAPI offload section {name!r}")
            budget.take(sec_size)

            sec_data = raw[sec_offset : sec_offset + sec_size]
            yield GPUCodeBlob.from_bytes(
                sec_data,
                vendor="intel",
                target_arch=self._detect_arch(sec_data),
                container_format="ze_binary",
                source_artifact=source_path,
                extraction_path=[source_path.name, name],
                extraction_method="ze_binary",
                container_metadata=self._parse_metadata(sec_data),
            )

    # ------------------------------------------------------------------
    # Architecture detection
    # ------------------------------------------------------------------

    def _detect_arch(self, data: bytes) -> str:
        """Name the Intel GPU this zebin targets, or ``"unknown"``.

        Two sources, tried in descending order of how much they actually know.

        There used to be a third: a table mapping the low byte of ``e_flags``
        to a product family. ``e_flags`` does not carry a product family --
        every real zebin has it set to zero -- so that table answered "Gen9"
        for Tiger Lake, DG2 and Meteor Lake alike, and, being consulted first,
        stopped the two real sources from ever running. It survived because the
        only fixture it resolved was a synthetic one built to match it.

        When neither source knows, say so. A wrong architecture is worse than
        an absent one: it sends a consumer to the wrong disassembler.
        """
        sections = self._named_sections(data)

        arch = _arch_from_intelgt_note(data, sections)
        if arch:
            return arch

        arch = self._detect_arch_from_ze_info(data, sections)
        if arch:
            return arch

        return "unknown"

    @staticmethod
    def _named_sections(data: bytes) -> list[dict[str, Any]]:
        """Return this ELF's sections with their names resolved, or ``[]``."""
        try:
            hdr = _elf.parse_elf_header(data)
            sections = _elf.parse_section_headers(data, hdr)
            if not sections:
                return []
            _elf.resolve_section_names(data, sections, hdr.get("e_shstrndx", 0))
        except (ExtractError, struct.error, IndexError):
            return []
        return sections

    def _detect_arch_from_ze_info(self, data: bytes, sections: list[dict[str, Any]] | None = None) -> str | None:
        """Try to detect architecture from .ze_info section content."""
        if sections is None:
            sections = self._named_sections(data)

        for sec in sections:
            name = sec.get("name", "")
            if name == ".ze_info":
                sec_data = data[sec["sh_offset"] : sec["sh_offset"] + sec["sh_size"]]
                text = sec_data.decode("utf-8", errors="replace")
                # Look for architecture hints in the YAML text
                text_lower = text.lower()
                if "xe2" in text_lower or "battlemage" in text_lower:
                    return "Xe2"
                if "xe_hpc" in text_lower or "ponte" in text_lower or "pvc" in text_lower:
                    return "XeHPC"
                if "xe_hpg" in text_lower or "dg2" in text_lower or "alchemist" in text_lower:
                    return "XeHPG"
                if "gen12" in text_lower or "tgl" in text_lower or "tiger" in text_lower:
                    return "Gen12"
                if "gen9" in text_lower or "skl" in text_lower or "skylake" in text_lower:
                    return "Gen9"
        return None

    # ------------------------------------------------------------------
    # ELF header parsing helpers
    # ------------------------------------------------------------------

    def _parse_metadata(self, data: bytes) -> dict[str, Any]:
        """Parse ELF sections to extract kernel names and ZE metadata.

        Looks for:
        - ``.text.<kernel>`` sections (kernel code)
        - Symbol table entries of type FUNC
        - ``.ze_info`` sections (SIMD width, GRF count, SLM, arguments)
        """
        metadata: dict[str, Any] = {}

        try:
            hdr = _elf.parse_elf_header(data)
        except (ExtractError, struct.error, IndexError):
            logger.debug("Failed to parse ELF header for ZE metadata extraction")
            return metadata

        if "e_shoff" not in hdr:
            return metadata

        endian = hdr["endian"]
        ei_class = hdr["ei_class"]

        try:
            sections = _elf.parse_section_headers(data, hdr)
        except (ExtractError, struct.error, IndexError):
            logger.debug("Failed to parse ZE binary section headers")
            return metadata

        if not sections:
            return metadata

        _elf.resolve_section_names(data, sections, hdr.get("e_shstrndx", 0))

        metadata["e_flags"] = hdr.get("e_flags", 0)

        note = _parse_intelgt_note(data, sections)
        if note:
            metadata["intelgt_note"] = note

        # Collect kernel names from .text.* sections
        kernel_names: list[str] = []
        section_info: list[dict[str, Any]] = []
        for sec in sections:
            name = sec.get("name", "")
            if name.startswith(".text.") and sec["sh_size"] > 0:
                kernel_name = name[len(".text.") :]
                if kernel_name:
                    kernel_names.append(kernel_name)
            # Also check for .kernel sections (ZE binary kernel format)
            if name.startswith(".kernel.") and sec["sh_size"] > 0:
                kernel_name = name[len(".kernel.") :]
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
            if strtab_sec is None and symtab_sec["sh_link"] < len(sections):
                strtab_sec = sections[symtab_sec["sh_link"]]

            if strtab_sec is not None:
                try:
                    symbols = _elf.parse_symbol_table(data, symtab_sec, strtab_sec, endian, ei_class)
                    for sym in symbols:
                        if sym["type"] == STT_FUNC and sym["name"]:
                            func_symbols.append(sym["name"])
                except (ExtractError, struct.error, IndexError):
                    logger.debug("Failed to parse ZE binary symbol table")

        # Merge kernel names
        all_kernels = list(dict.fromkeys(kernel_names + func_symbols))
        metadata["kernel_names"] = all_kernels

        # Parse .ze_info section for kernel metadata
        ze_info_data = self._parse_ze_info_sections(data, sections)
        if ze_info_data:
            metadata["ze_info"] = ze_info_data

        return metadata

    def _parse_ze_info_sections(self, data: bytes, sections: list[dict[str, Any]]) -> dict[str, Any]:
        """Parse .ze_info sections for kernel metadata.

        The .ze_info section contains YAML-formatted metadata about kernels
        including SIMD size, GRF count, SLM size, and kernel arguments.
        """
        ze_info: dict[str, Any] = {}

        for sec in sections:
            name = sec.get("name", "")
            if name != ".ze_info":
                continue

            sec_data = data[sec["sh_offset"] : sec["sh_offset"] + sec["sh_size"]]
            text = sec_data.decode("utf-8", errors="replace")

            # Simple YAML-like key-value parsing (avoiding yaml dependency)
            ze_info["raw_text"] = text
            ze_info.update(self._parse_ze_info_text(text))

        return ze_info

    def _parse_ze_info_text(self, text: str) -> dict[str, Any]:
        """Parse .ze_info YAML text with a simple line-by-line parser.

        Extracts:
        - simd_size
        - grf_count
        - slm_size
        - kernel arguments
        """
        result: dict[str, Any] = {}
        current_kernel: str | None = None
        kernels: dict[str, dict[str, Any]] = {}

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            # Look for kernel name
            if stripped.startswith("- name:"):
                current_kernel = stripped.split(":", 1)[1].strip().strip("'\"")
                kernels[current_kernel] = {}
                continue

            if current_kernel and ":" in stripped:
                key, _, value = stripped.partition(":")
                key = key.strip().strip("-").strip()
                value = value.strip().strip("'\"")
                if key in ("simd_size", "grf_count", "slm_size"):
                    parsed = _parse_small_int(value)
                    if parsed is not None:
                        kernels[current_kernel][key] = parsed
                elif key == "has_barriers" and value.lower() in ("true", "1"):
                    kernels[current_kernel]["has_barriers"] = True
                elif key == "has_dpas" and value.lower() in ("true", "1"):
                    kernels[current_kernel]["has_dpas"] = True

        if kernels:
            result["kernels"] = kernels

        return result

    # ------------------------------------------------------------------
    # oneAPI offload bundle detection
    # ------------------------------------------------------------------

    def _has_oneapi_offload_marker(self, content_head: bytes) -> bool:
        """Check for oneAPI offload bundle markers in a host ELF."""
        return ONEAPI_OFFLOAD_MAGIC in content_head
