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

# The lowest SM version NVIDIA has shipped in this ELF format: sm_20, Fermi.
#
# This was 50, on the claim that nothing below it exists.  That is simply
# false -- Fermi is sm_20/sm_21 and Kepler is sm_30/sm_35/sm_37 -- and using
# it as the layout discriminator turned every pre-Maxwell cubin into
# ``unknown``.  Both the format markers (0x02, 0x04, 0x0a) and the legacy
# version nibble at bits[15:8] (0x05, 0x0d) sit below 20, and no SM version
# does, so 20 separates "this byte is an architecture" from "this byte is
# structure" for every layout observed.
_MIN_KNOWN_SM = 20
# Upper sanity bound.  Room for architectures past sm_121 without accepting
# an arbitrary byte from a corrupt header as an architecture.
_MAX_KNOWN_SM = 200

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

# .nv.info entries.  Each starts with a format byte and an attribute byte.
# NVAL/BVAL/HVAL entries are four bytes with any value in the low bytes of the
# second half-word; only SVAL carries a size, followed by that many bytes.
# The IDs and formats below were read off nvcc 13.5 output and named by
# ``cuobjdump -elf`` from CUDA 12.4, which still decodes them.  This table
# used to be keyed on a 16-bit (id, size) misreading: "REGCOUNT" 0x1704 was
# really KPARAM_INFO, and HVAL values were taken for sizes and skipped over.
EIFMT_NVAL = 0x01
EIFMT_BVAL = 0x02
EIFMT_HVAL = 0x03
EIFMT_SVAL = 0x04

# In the file-wide .nv.info, as SVAL (function symbol index u32, value u32).
EIATTR_FRAME_SIZE = 0x11
EIATTR_MIN_STACK_SIZE = 0x12
EIATTR_MAX_STACK_SIZE = 0x23
EIATTR_REGCOUNT = 0x2F
# In .nv.info.<kernel>.
EIATTR_MAX_THREADS = 0x05  # SVAL, (x, y, z) from __launch_bounds__
EIATTR_CBANK_PARAM_SIZE = 0x19  # HVAL
EIATTR_MAXREG_COUNT = 0x1B  # HVAL
EIATTR_NUM_BARRIERS = 0x4C  # BVAL

_PER_FUNCTION_ATTRS = {
    EIATTR_REGCOUNT: "register_count",
    EIATTR_FRAME_SIZE: "frame_size",
    EIATTR_MIN_STACK_SIZE: "min_stack_size",
    EIATTR_MAX_STACK_SIZE: "max_stack_size",
}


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
        the optional ``"a"``/``"f"`` arch-variant flag (e.g. sm_90a).
        ``(0, "")`` means "could not determine" and surfaces as
        ``target_arch == "unknown"``.

        Two ``e_flags`` layouts exist, and which one is in use is decided
        by the **low byte**:

        * **Legacy layout** -- the low byte *is* the SM version.
          ``e_flags & 0xff`` yields 50/52/60/61/70/75/80/86/89/90.

        * **Versioned layout** -- the low byte is a small format marker
          and the SM version moves to bits[15:8]::

              sm_100  (CUDA 12) e_flags=0x06006402 low=0x02 sm@[15:8]=0x64=100
              sm_120a (CUDA 12) e_flags=0x0600780a low=0x0a sm@[15:8]=0x78=120
              sm_80   (CUDA 13) e_flags=0x06005004 low=0x04 sm@[15:8]=0x50=80
              sm_90   (CUDA 13) e_flags=0x06005a04 low=0x04 sm@[15:8]=0x5a=90

        The two are told apart by asking *which byte looks like an
        architecture*, not by enumerating markers.  SM versions run from
        20 (Fermi) to 121; the format markers (0x02, 0x04, 0x0a) and the
        legacy version nibble at bits[15:8] (0x05, 0x0d) all sit below
        20.  So exactly one of the two bytes is in SM range, and that
        one is the version.  When both are, or neither is, the header
        does not identify a layout and this reports unknown.

        Enumerating the markers instead is what broke this before: the
        set was ``{0x02, 0x0a}``, drawn from CUDA 12 output, and CUDA 13
        introduced ``0x04`` for the pre-Blackwell targets.  Unrecognised
        markers fell through to the legacy branch, so every CUDA 13
        cubin for sm_75..sm_90a -- A100 and H100 among them -- reported
        ``sm_4``.  Nothing here carries a list that can fall out of date.

        A plain ``low >= 50`` boundary was the first attempt at that and
        was wrong in the other direction: it rested on "NVIDIA has never
        shipped an SM below 50", which Fermi (sm_20) and Kepler (sm_30)
        both falsify, and it turned every pre-Maxwell cubin into
        ``unknown``.

        The arch-variant suffix is *not* reliably present in ``e_flags``.
        CUDA 12 set bit ``0x08`` of the marker for it, but CUDA 13 emits
        byte-identical flags for sm_120, sm_120a and sm_120f.  So the
        suffix is read from the ``.note.nv.tkinfo`` note, which records
        the ``-arch`` the toolkit was invoked with, and is only believed
        when its SM number agrees with the one in ``e_flags``.  When the
        note is absent the base architecture is reported: under-specified
        rather than wrong.
        """
        ei_class, endian, _ = _elf.elf_params(data)
        # e_flags sits at 48 in a 64-bit header and 36 in a 32-bit one.
        offset = 48 if ei_class == ELFCLASS64 else 36
        try:
            flags = u32(data, offset, endian, "cubin e_flags")
        except ExtractError:
            return 0, ""

        low_byte = flags & 0xFF
        high_byte = (flags >> 8) & 0xFF
        low_is_sm = _MIN_KNOWN_SM <= low_byte <= _MAX_KNOWN_SM
        high_is_sm = _MIN_KNOWN_SM <= high_byte <= _MAX_KNOWN_SM

        if low_is_sm and not high_is_sm:
            sm = low_byte
            # Legacy arch variant: bits[15:8] == 0x0d (observed on sm_90a).
            suffix = "a" if high_byte == 0x0D else ""
        elif high_is_sm and not low_is_sm:
            sm = high_byte
            # CUDA 12 marker carried the variant in bit 0x08 (0x0a =
            # 0x02 | 0x08).  CUDA 13 dropped it; the note below is then
            # the only source.
            suffix = "a" if low_byte & 0x08 else ""
        else:
            # Either byte could be the version, or neither can.  A corrupt
            # header reaches here; nothing NVIDIA emits does.  Guessing which
            # half to believe is how ``sm_4`` happened, so decline instead.
            logger.debug(
                "cubin e_flags=0x{:08x} does not identify a layout " "(low=0x{:02x}, high=0x{:02x}); reporting unknown",
                flags,
                low_byte,
                high_byte,
            )
            return 0, ""

        if not _MIN_KNOWN_SM <= sm <= _MAX_KNOWN_SM:
            logger.debug(
                "cubin e_flags=0x{:08x} yields implausible SM {}; reporting unknown",
                flags,
                sm,
            )
            return 0, ""

        noted = self._tkinfo_arch(data)
        if noted is not None:
            noted_sm, noted_suffix = noted
            if noted_sm == sm:
                return sm, noted_suffix
            logger.debug(
                "cubin .note.nv.tkinfo says sm_{} but e_flags says sm_{}; trusting e_flags",
                noted_sm,
                sm,
            )
        return sm, suffix

    def _tkinfo_arch(self, data: bytes) -> tuple[int, str] | None:
        """Read the ``-arch`` the toolkit was invoked with, if recorded.

        ``.note.nv.tkinfo`` holds the compiler command line, which is
        where ``cuobjdump`` itself recovers ``sm_90a`` from a cubin whose
        ``e_flags`` are identical to a plain ``sm_90``.  Returns
        ``(sm, suffix)`` or ``None`` when the note is missing or does not
        parse -- absence is normal (the note can be stripped), so it is
        not an error.
        """
        try:
            hdr = _elf.parse_elf_header(data)
            sections = _elf.parse_section_headers(data, hdr)
            _elf.resolve_section_names(data, sections, hdr.get("e_shstrndx", 0))
        except ExtractError:
            return None
        for sec in sections:
            if sec.get("name") != ".note.nv.tkinfo":
                continue
            try:
                blob = _section_bytes(data, sec)
            except ExtractError:
                return None
            marker = b"-arch sm_"
            i = blob.find(marker)
            if i == -1:
                return None
            j = i + len(marker)
            digits = ""
            while j < len(blob) and blob[j : j + 1].isdigit():
                digits += chr(blob[j])
                j += 1
            if not digits:
                return None
            suffix = ""
            if j < len(blob) and blob[j : j + 1] in (b"a", b"f"):
                suffix = chr(blob[j])
            try:
                return int(digits), suffix
            except ValueError:
                return None
        return None

    @staticmethod
    def _iter_nv_info(sec_data: bytes, endian: str) -> Iterator[tuple[int, int, int, bytes]]:
        """Yield ``(format, attribute, value, payload)`` for each entry.

        ``value`` is the inline value of a BVAL/HVAL entry (0 otherwise);
        ``payload`` is the bytes of an SVAL entry (empty otherwise).  A
        truncated entry ends the walk.
        """
        pos = 0
        while pos + 4 <= len(sec_data):
            fmt = sec_data[pos]
            attr = sec_data[pos + 1]
            half = u16(sec_data, pos + 2, endian, ".nv.info entry")
            pos += 4
            if fmt == EIFMT_SVAL:
                if pos + half > len(sec_data):
                    return
                yield fmt, attr, 0, read_slice(sec_data, pos, half, ".nv.info payload")
                pos += half
            elif fmt == EIFMT_BVAL:
                yield fmt, attr, half & 0xFF, b""
            elif fmt in (EIFMT_NVAL, EIFMT_HVAL):
                yield fmt, attr, half, b""
            else:
                # An unknown format has an unknown length; stop rather than
                # misread everything after it.
                return

    def _parse_nv_info(self, data: bytes, sec: dict[str, Any], endian: str) -> dict[str, Any]:
        """Parse a kernel's own ``.nv.info.<kernel>`` section."""
        info: dict[str, Any] = {}
        for fmt, attr, value, payload in self._iter_nv_info(_section_bytes(data, sec), endian):
            if attr == EIATTR_CBANK_PARAM_SIZE and fmt == EIFMT_HVAL:
                info["param_cbank_size"] = value
            elif attr == EIATTR_MAXREG_COUNT and fmt == EIFMT_HVAL:
                info["max_register_count"] = value
            elif attr == EIATTR_NUM_BARRIERS and fmt in (EIFMT_BVAL, EIFMT_HVAL):
                info["num_barriers"] = value
            elif attr == EIATTR_MAX_THREADS and fmt == EIFMT_SVAL and len(payload) >= 12:
                dims = [u32(payload, k, endian, "EIATTR_MAX_THREADS") for k in (0, 4, 8)]
                info["max_threads_dims"] = dims
                product = 1
                for d in dims:
                    product *= d or 1
                info["max_threads_per_block"] = product
        return info

    def _parse_global_nv_info(
        self, data: bytes, sec: dict[str, Any], endian: str, symbol_names: list[str]
    ) -> dict[str, dict[str, int]]:
        """Parse the file-wide ``.nv.info``: per-function register count,
        frame size and stack sizes, keyed by function symbol name.
        """
        out: dict[str, dict[str, int]] = {}
        for fmt, attr, _value, payload in self._iter_nv_info(_section_bytes(data, sec), endian):
            key = _PER_FUNCTION_ATTRS.get(attr)
            if key is None or fmt != EIFMT_SVAL or len(payload) < 8:
                continue
            index = u32(payload, 0, endian, ".nv.info symbol index")
            if not 0 < index < len(symbol_names) or not symbol_names[index]:
                continue
            out.setdefault(symbol_names[index], {})[key] = u32(payload, 4, endian, f".nv.info {key}")
        return out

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
        symbol_names: list[str] = []
        if symtab_sec is not None:
            # Find the associated string table
            if strtab_sec is None and symtab_sec["sh_link"] < len(sections):
                strtab_sec = sections[symtab_sec["sh_link"]]

            if strtab_sec is not None:
                try:
                    symbols = _elf.parse_symbol_table(data, symtab_sec, strtab_sec, endian, ei_class)
                    symbol_names = [sym["name"] for sym in symbols]
                    for sym in symbols:
                        if sym["type"] == STT_FUNC and sym["name"]:
                            func_symbols.append(sym["name"])
                except (ExtractError, struct.error, IndexError):
                    logger.debug("Failed to parse symbol table")

        # Merge kernel names: prefer symbol table but include section-based
        all_kernels = list(dict.fromkeys(kernel_names + func_symbols))
        metadata["kernel_names"] = all_kernels

        # Per-kernel launch metadata, keyed by kernel name.  A kernel is a
        # .text.<name> section; device functions inlined into it are not keys.
        kernels = {name[len(".text.") :]: sec for sec in sections if (name := sec.get("name", "")).startswith(".text.")}
        nv_info_data: dict[str, Any] = {}
        per_function: dict[str, dict[str, int]] = {}
        for sec in sections:
            name = sec.get("name", "")
            try:
                if name == ".nv.info":
                    per_function = self._parse_global_nv_info(data, sec, endian, symbol_names)
                elif name.startswith(".nv.info."):
                    parsed = self._parse_nv_info(data, sec, endian)
                    if parsed:
                        nv_info_data.setdefault(name[len(".nv.info.") :], {}).update(parsed)
            except (ExtractError, struct.error, IndexError):
                logger.debug("Failed to parse {} section", name)
        for kernel, text_sec in kernels.items():
            record = nv_info_data.setdefault(kernel, {})
            record.update(per_function.get(kernel, {}))
            # The top byte of a kernel's .text sh_info is its register count;
            # it agrees with EIATTR_REGCOUNT and is there when that is not.
            regs = (int(text_sec.get("sh_info", 0)) >> 24) & 0xFF
            if regs and "register_count" not in record:
                record["register_count"] = regs
        for sec in sections:
            name = sec.get("name", "")
            if name.startswith(".nv.shared.") and name[len(".nv.shared.") :] in kernels:
                nv_info_data.setdefault(name[len(".nv.shared.") :], {})["shared_memory_size"] = int(sec["sh_size"])
        nv_info_data = {k: v for k, v in nv_info_data.items() if v}

        if nv_info_data:
            metadata["nv_info"] = nv_info_data

        return metadata
