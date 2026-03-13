# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for NVIDIA GSP (GPU System Processor) RISC-V firmware.

R535+ NVIDIA drivers ship the GSP firmware as a wrapper ELF named
``gsp_<chip>.bin`` (e.g. ``gsp_ga10x.bin``) or ``gsp-<version>.bin``.
The wrapper is a RISC-V *relocatable* ELF whose only meaningful section
is a ``.fwimage`` PROGBITS region containing a complete bundled
microkernel filesystem — multiple per-chip kernel ELFs plus user-space
ELFs (init, server processes) all in a single 23–60 MB blob.

This plugin:

1. Recognizes the wrapper-ELF + ``.fwimage`` pattern (RISC-V machine
   ``EM_RISCV`` = 0xF3, relocatable ELF, presence of a ``.fwimage``
   section).
2. Extracts ``.fwimage`` and scans it for nested RISC-V ELF executables
   — 4 to 8 of them on the images seen so far.
3. Yields one ``GPUCodeBlob`` per nested ELF, plus one carrying the
   whole wrapper file with the bundle layout in ``container_metadata``.

The nested ELFs are real, analyzable RISC-V code (entropy ~7.0, not
encrypted). The wrapper-ELF symbol names (``_binary__dvs_p4_build_*_
LibOS_riscv64_*``) identify the firmware as NVIDIA LibOS v3.1.0 — a
capability-based microkernel — running on the GSP RISC-V core.

The layout below was reverse-engineered against an R570
``gsp_ga10x.bin`` (60 MB) and an R535 ``gsp-535.113.01.bin`` (23 MB).
NVIDIA publishes no format documentation, so treat it as empirical:
it holds for those two images and for the R535+ wrapper-ELF shape in
general, and may not hold for a future driver branch.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from loguru import logger

from gpu_extract._safe import Budget, DisjointRanges, u16, u32, u64
from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

_EM_RISCV = 0xF3
_FWIMAGE_NAME = b".fwimage"

# A modern GSP image bundles 4-8 nested ELFs. The cap is set well above that so
# a larger real image still extracts, while a crafted region packed with ELF
# headers every 64 bytes cannot turn 256 KiB into half a gigabyte of blobs.
_MAX_NESTED_ELFS = 64

# Wrapper ELFs run 23-60 MB. detect() and extract() both refuse anything past
# this rather than reading it: the old detect() called read_bytes() on any file
# beginning with \x7fELF, so a 3 GiB sparse ELF raised MemoryError out of what
# base.py documents as a cheap sniff over content_head.
_MAX_FIRMWARE_BYTES = 512 * 1024 * 1024

# The section header table is bounded by the ELF format: e_shnum and
# e_shentsize are both 16-bit, so 4 MiB is the most a legal table can occupy.
_MAX_SECTION_TABLE_BYTES = 64 * 1024 * 1024

_PLUGIN_NAME = "gsp_riscv"

# The GSP is a RISC-V core on an NVIDIA die, so the silicon vendor is NVIDIA.
# This used to emit ``"nvidia_gsp"``, which put the *format* in the field that
# names the *vendor* -- and made a caller filtering on vendor miss it.  The
# distinction is already carried, twice over, by ``container_format``
# (``libos_wrapper_elf`` / ``riscv64_elf``) and ``target_arch``
# (``riscv64-libos-*``).
_VENDOR = "nvidia"


def _read_at(fh: BinaryIO, offset: int, size: int, cap: int) -> bytes:
    """Read *size* bytes at *offset*, refusing anything past *cap*.

    Used where an offset came out of the file being parsed, so the length is
    checked before it is handed to ``read()``.
    """
    if offset < 0 or size < 0 or size > cap:
        raise ExtractError(f"gsp: refusing a {size}-byte read at offset {offset}")
    fh.seek(offset)
    return fh.read(size)


def _find_section_in_file(fh: BinaryIO, file_size: int, name: bytes) -> tuple[int, int] | None:
    """Return ``(offset, size)`` of the named section in an ELF64 file.

    Seeks rather than reading the file in, so this is safe to call from
    ``detect()``: it touches the ELF header, the section header table and the
    section-name string table, and nothing else.
    """
    head = _read_at(fh, 0, 64, 64)
    if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2:  # ELFCLASS64
        return None
    # ELF64 header field offsets:
    #   e_shoff @ 0x28 (u64), e_shentsize @ 0x3a (u16),
    #   e_shnum @ 0x3c (u16), e_shstrndx @ 0x3e (u16).
    e_shoff = u64(head, 0x28, what="gsp e_shoff")
    e_shentsize = u16(head, 0x3A, what="gsp e_shentsize")
    e_shnum = u16(head, 0x3C, what="gsp e_shnum")
    e_shstrndx = u16(head, 0x3E, what="gsp e_shstrndx")
    if e_shentsize < 0x40 or e_shoff + e_shnum * e_shentsize > file_size:
        return None

    table = _read_at(fh, e_shoff, e_shnum * e_shentsize, _MAX_SECTION_TABLE_BYTES)
    if len(table) < e_shnum * e_shentsize:
        return None

    # String table holds section names.
    if e_shstrndx >= e_shnum:
        return None
    strtab_hdr = e_shstrndx * e_shentsize
    strtab_off = u64(table, strtab_hdr + 0x18, what="gsp shstrtab offset")
    strtab_size = u64(table, strtab_hdr + 0x20, what="gsp shstrtab size")
    if strtab_off + strtab_size > file_size:
        return None
    strtab = _read_at(fh, strtab_off, strtab_size, _MAX_SECTION_TABLE_BYTES)

    for i in range(e_shnum):
        sh = i * e_shentsize
        name_idx = u32(table, sh, what=f"gsp section {i} name index")
        if name_idx >= len(strtab):
            continue
        sec_name_end = strtab.find(b"\x00", name_idx)
        sec_name = strtab[name_idx : sec_name_end if sec_name_end != -1 else len(strtab)]
        if sec_name == name:
            sec_off = u64(table, sh + 0x18, what=f"gsp section {i} offset")
            sec_size = u64(table, sh + 0x20, what=f"gsp section {i} size")
            return (sec_off, sec_size)
    return None


def _find_nested_riscv_elfs(data: bytes) -> list[dict]:
    """Locate every embedded RISC-V ELF executable inside *data*.

    The .fwimage region of a GSP firmware blob holds 4–8 nested RISC-V
    ELFs back-to-back, each aligned to a small page boundary.
    We match by ELF magic plus the ``e_machine == EM_RISCV`` field and
    estimate per-image size from the section header table offsets.
    """
    nested: list[dict] = []
    for m in re.finditer(b"\x7fELF", data):
        if len(nested) >= _MAX_NESTED_ELFS:
            logger.warning(
                "gsp_riscv: stopping the nested-ELF scan at the {}-image cap",
                _MAX_NESTED_ELFS,
            )
            break
        off = m.start()
        if off + 0x40 > len(data):
            continue
        e_ident_class = data[off + 4]
        e_ident_data = data[off + 5]
        # ELF64 little-endian is what GSP uses; ignore others.
        if e_ident_class != 2 or e_ident_data != 1:
            continue
        e_type = u16(data, off + 0x10, what="nested ELF e_type")
        e_machine = u16(data, off + 0x12, what="nested ELF e_machine")
        if e_machine != _EM_RISCV or e_type not in (1, 2):  # REL or EXEC
            continue
        e_entry = u64(data, off + 0x18, what="nested ELF e_entry")
        e_shoff = u64(data, off + 0x28, what="nested ELF e_shoff")
        e_shentsize = u16(data, off + 0x3A, what="nested ELF e_shentsize")
        e_shnum = u16(data, off + 0x3C, what="nested ELF e_shnum")
        size_estimate = e_shoff + e_shnum * e_shentsize
        # Discriminator: e_entry in canonical RISC-V kernel half
        # (top-bit set on 64-bit) is the LibOS kernel image; user-space
        # entries are positive addresses near 0x1000000.
        role = "kernel" if e_entry >= 0xFFFF_FFFF_0000_0000 else "user"
        nested.append(
            {
                "offset": off,
                "size_estimate_bytes": size_estimate,
                "e_type": e_type,
                "e_entry": f"0x{e_entry:016x}",
                "role": role,
            }
        )
    return nested


def _looks_like_libos_head(head: bytes) -> bool:
    """Cheap part of the LibOS check: is this an ELF64 LE relocatable RISC-V object?

    Answered from ``content_head`` alone, so a file that is not a GSP wrapper
    is rejected before anything touches the disk.
    """
    if len(head) < 0x40 or head[:4] != b"\x7fELF":
        return False
    if head[4] != 2 or head[5] != 1:
        return False
    e_type = u16(head, 0x10, what="gsp e_type")
    e_machine = u16(head, 0x12, what="gsp e_machine")
    return e_type == 1 and e_machine == _EM_RISCV


class GspRiscvIngestPlugin:
    """Ingest plugin for NVIDIA GSP RISC-V firmware (LibOS).

    Detection is content-based — the file must be a relocatable
    RISC-V ELF with a ``.fwimage`` section. The filename does not
    matter (no false-positive on similarly-named non-GSP blobs).
    """

    name: str = _PLUGIN_NAME
    supported_extensions: set[str] = {".bin"}
    supported_magic_bytes: list[bytes] = [b"\x7fELF"]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Sniff without reading the file in.

        The header check runs against ``content_head``; only a file that
        already looks like a RISC-V wrapper ELF gets a seek-based lookup for
        its ``.fwimage`` section. This used to call ``read_bytes()`` on any
        file starting with ``\x7fELF``, which meant a 3 GiB sparse ELF raised
        ``MemoryError`` out of detection.
        """
        if not _looks_like_libos_head(content_head):
            return False
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            logger.warning("gsp_riscv: cannot stat {}: {}", source_path, exc)
            return False
        if size > _MAX_FIRMWARE_BYTES:
            logger.warning(
                "gsp_riscv: {} is {} bytes, past the {}-byte firmware cap; not claiming it",
                source_path,
                size,
                _MAX_FIRMWARE_BYTES,
            )
            return False
        try:
            with source_path.open("rb") as fh:
                return _find_section_in_file(fh, size, _FWIMAGE_NAME) is not None
        except ExtractError as exc:
            logger.warning("gsp_riscv: {} has an unreadable section table: {}", source_path, exc)
            return False
        except OSError as exc:
            logger.warning("gsp_riscv: read failed for {}: {}", source_path, exc)
            return False

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            logger.warning("gsp_riscv: cannot stat {}: {}", source_path, exc)
            return
        if size > _MAX_FIRMWARE_BYTES:
            logger.warning(
                "gsp_riscv: refusing {} at {} bytes, past the {}-byte firmware cap",
                source_path,
                size,
                _MAX_FIRMWARE_BYTES,
            )
            return
        try:
            data = source_path.read_bytes()
        except OSError as exc:
            logger.warning("gsp_riscv: read failed for {}: {}", source_path, exc)
            return
        except MemoryError:
            logger.warning("gsp_riscv: {} does not fit in memory ({} bytes)", source_path, size)
            return

        with source_path.open("rb") as fh:
            sec = _find_section_in_file(fh, size, _FWIMAGE_NAME)
        if sec is None:
            logger.warning("gsp_riscv: {} has no .fwimage section", source_path)
            return
        fwimage_off, fwimage_size = sec
        if fwimage_off + fwimage_size > len(data):
            logger.warning(
                "gsp_riscv: {} .fwimage region [{}..{}] exceeds file ({} bytes)",
                source_path,
                fwimage_off,
                fwimage_off + fwimage_size,
                len(data),
            )
            return
        fwimage = data[fwimage_off : fwimage_off + fwimage_size]

        nested = _find_nested_riscv_elfs(fwimage)

        # Filename markers from the embedded filesystem directory.
        # Each filename appears twice in .fwimage: once in an early
        # string-table region (~0x3000-0x4000) where the kernel
        # references the name as a literal, and once in the LibOS
        # filesystem directory (later in the file). The directory's
        # entries are what specify the *load order* — which is also
        # the order nested ELFs appear in the body.
        #
        # Strategy: locate every occurrence; dedupe by name keeping
        # the LATEST offset (directory entries are after string
        # references); then sort by offset to recover load order.
        name_to_last_off: dict[str, int] = {}
        for m in re.finditer(rb"(kernel_[a-z0-9]+|init|server[0-9_]*)\.elf", fwimage):
            nm = m.group(0).decode("ascii", errors="replace")
            name_to_last_off[nm] = m.start()
        fs_names = [nm for nm, _ in sorted(name_to_last_off.items(), key=lambda kv: kv[1])]

        # Provenance: the wrapper ELF's only meaningful symbol is the
        # build path that produced .fwimage. Capture it into
        # container_metadata so the firmware's origin travels with the
        # blob instead of needing a separate readelf pass.
        # Symbol table sits in .symtab (string table per e_link).
        build_path = ""
        for m in re.finditer(rb"_binary_[A-Za-z0-9_]+_(?:start|end|size)", data):
            build_path = m.group(0).decode("ascii", errors="replace")
            break

        bundle_meta = {
            "container_format_family": "nvidia_gsp",
            "format": "libos_wrapper_elf",
            "fwimage_offset_bytes": fwimage_off,
            "fwimage_size_bytes": fwimage_size,
            "nested_elf_count": len(nested),
            "nested_elves": nested,
            "filesystem_names": fs_names,
            "build_path_marker": build_path,
        }
        logger.info(
            "gsp_riscv: {} ({} bytes, .fwimage {} bytes, {} nested RISC-V ELFs, fs entries: {})",
            source_path.name,
            len(data),
            fwimage_size,
            len(nested),
            ", ".join(fs_names) if fs_names else "(unnamed)",
        )

        # The wrapper file itself, whole. The bundle layout it was parsed
        # into travels alongside it in container_metadata.
        budget = Budget(len(data), what=f"gsp firmware {source_path.name}")
        budget.take(len(data))
        yield GPUCodeBlob.from_bytes(
            data,
            vendor=_VENDOR,
            target_arch="riscv64-libos-bundle",
            container_format="libos_wrapper_elf",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method=_PLUGIN_NAME,
            container_metadata={**bundle_meta, "extraction_variant": "wrapper"},
        )

        # One blob per nested ELF. Match each ELF to its directory
        # entry by load-order: the i-th unique filename in the LibOS
        # filesystem directory corresponds to the i-th nested ELF
        # (loader installs entries in directory order before reading
        # ELF data). ELFs beyond the named entries are anonymous
        # server processes loaded by init.
        claimed = DisjointRanges()
        for i, n in enumerate(nested):
            elf_off = n["offset"]
            elf_size = n["size_estimate_bytes"]
            if elf_size <= 0 or elf_off + elf_size > len(fwimage):
                # Skip implausible entries rather than yielding garbage.
                continue
            # Nested images sit back-to-back, so their extents do not overlap.
            # A crafted region where every candidate claims everything from
            # itself to the end of the region is what turned 256 KiB into
            # 0.5 GiB; treat the later candidate as a stray ELF magic.
            try:
                claimed.claim(elf_off, elf_size, f"nested ELF {i}")
            except ExtractError as exc:
                logger.warning("gsp_riscv: {}; skipping this candidate", exc)
                continue
            budget.take(elf_size)
            payload = fwimage[elf_off : elf_off + elf_size]

            name_hint = fs_names[i] if i < len(fs_names) else ""
            extraction_subpath = [
                source_path.name,
                ".fwimage",
                name_hint or f"elf[{i}]@0x{elf_off:x}",
            ]
            target_arch = "riscv64-libos-kernel" if n["role"] == "kernel" else "riscv64-libos-user"
            yield GPUCodeBlob.from_bytes(
                payload,
                vendor=_VENDOR,
                target_arch=target_arch,
                container_format="riscv64_elf",
                source_artifact=source_path,
                extraction_path=extraction_subpath,
                extraction_method=_PLUGIN_NAME,
                container_metadata={
                    # ``extraction_method`` names the plugin; which of its two
                    # paths produced these bytes is recorded here.
                    "extraction_variant": "nested_elf",
                    "parent_container": "libos_wrapper_elf",
                    "fwimage_offset_bytes": elf_off,
                    "size_bytes": elf_size,
                    "e_entry": n["e_entry"],
                    "role": n["role"],
                    "filename_hint": name_hint,
                },
            )


__all__ = ["GspRiscvIngestPlugin"]
