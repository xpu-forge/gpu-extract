# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for macOS Mach-O host binaries with embedded GPU code.

A Mach-O image is what macOS uses in place of ELF or PE for its
``.dylib`` / ``.bundle`` / ``.framework`` binaries and for
executables.  The file layout is a small fixed-size header followed
by a sequence of load commands; ``LC_SEGMENT_64`` commands enumerate
segments, each containing a list of sections (``struct section_64``)
with 16-byte ``sectname`` and ``segname`` fields.

On macOS, CUDA / HIP / oneAPI toolchains emit a host image whose GPU
device code lives in named sections, typically ``__nv_fatbin`` /
``__hip_fatbin`` inside the ``__DATA`` or a dedicated ``__NVIDIA`` /
``__HIP`` segment.  Unlike PE, Mach-O section names are not length-
limited to 8 bytes, so we match full names.

Universal ("fat") images are the norm on Apple Silicon: a fat file
is a directory of complete thin Mach-O images, one per architecture,
and every offset inside a slice is relative to that slice's start.
Each slice is walked in turn and its section offsets rebased to the
file, so a fat wrapper yields exactly what the thin images inside it
would.

We walk the load commands and sections directly with ``struct``
rather than pulling in ``macholib`` -- the format is stable enough
that the fixed-layout parser is reliable, and Mach-O support then
costs no dependency at all.  Embedded payload dispatch mirrors
:mod:`gpu_extract.plugins.pe_host`.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from loguru import logger

from gpu_extract._safe import (
    MAX_BLOBS_PER_ARTIFACT,
    Budget,
    DisjointRanges,
    conflicting_extents,
    input_cost_of,
    read_slice,
    unpack_at,
)
from gpu_extract._sections import macho_names
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_clang_bundle import CLANG_OFFLOAD_MAGIC, AmdClangBundleIngestPlugin
from gpu_extract.plugins.fatbin import FATBIN_MAGIC, FatbinIngestPlugin
from gpu_extract.types import GPUCodeBlob

FATBIN_MAGIC_LE = FATBIN_MAGIC.to_bytes(4, "little")

# Mach-O magics for a *thin* image -- one architecture, header at offset 0.
_THIN_MACHO_MAGICS: frozenset[bytes] = frozenset(
    {
        b"\xfe\xed\xfa\xce",  # MH_MAGIC (32-bit)
        b"\xce\xfa\xed\xfe",  # MH_CIGAM (32-bit reversed)
        b"\xfe\xed\xfa\xcf",  # MH_MAGIC_64
        b"\xcf\xfa\xed\xfe",  # MH_CIGAM_64
    }
)

# Universal ("fat") wrapper magics.  A fat file is a directory of complete thin
# images; the ABI writes the fat header big-endian, and FAT_CIGAM is the same
# value byte-swapped.
_FAT_MAGICS: frozenset[bytes] = frozenset(
    {
        b"\xca\xfe\xba\xbe",  # FAT_MAGIC
        b"\xbe\xba\xfe\xca",  # FAT_CIGAM
    }
)

_MACHO_MAGICS: frozenset[bytes] = _THIN_MACHO_MAGICS | _FAT_MAGICS

# ``supported_magic_bytes`` is public and gets compared, printed and logged, so
# it must not change from run to run. Iterating a frozenset of bytes orders it
# by hash, and PYTHONHASHSEED randomises that per process, so the list was a
# different permutation of the same six magics in every process. Sort it once
# here instead.
_MACHO_MAGICS_ORDERED: tuple[bytes, ...] = tuple(sorted(_MACHO_MAGICS))

# The reversed magics are the ones whose fields are little-endian on disk.
_LE_MACHO_MAGICS: frozenset[bytes] = frozenset({b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe"})

_MACHO_64_MAGICS: frozenset[bytes] = frozenset({b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe"})

# GPU section names.  Matched as exact section names (up to the first
# NUL) OR as prefixes of section names (for split payloads like
# ``__nv_fatbin.1``).
#
# Mach-O stores ``sectname`` in a fixed 16-byte field, so a longer name is
# written truncated to 16 bytes and a prefix longer than that can never match
# anything.  ``__nvFatBinSegment`` (17) and ``__hipFatBinSegment`` (18) were
# listed in their full form only, and so were dead entries.  Both forms are
# listed now -- the truncation is the one that matches a real image, the full
# name records what the toolchain calls the section -- the way
# :mod:`gpu_extract.plugins.pe_host` lists both the full and the
# 8-byte-truncated PE names.
#: Full names, __-prefixed variants and their 16-character truncations,
#: derived from the shared table. Two of these can never appear in full:
#: __nvFatBinSegment is 17 characters and __hipFatBinSegment is 18, against
#: a 16-byte sectname field.
_GPU_SECTION_PREFIXES: tuple[str, ...] = tuple(sorted(macho_names()))

# Apple Metal shader code sections. Unlike the fatbin sections above (which
# carry an *embedded container* handed to another plugin), these hold raw
# AGX machine code directly, in Metal-shader Mach-O images. Matched as exact
# section names; ``__text`` (normal CPU code) is deliberately excluded.
# Experimental: tested only on a synthesised image. A ``.metallib`` in Apple's
# ``MTLB`` container format is not a Mach-O and is not recognised here.
_APPLE_AGX_SECTIONS: frozenset[str] = frozenset({"__compute", "__fragment", "__vertex", "__kernel", "__visible"})


# Load commands live at the front of the image and their total size is in the
# header, so detection reads that window and stops -- it used to call
# read_bytes() on the whole file.
_MAX_LOAD_COMMAND_BYTES = 64 * 1024 * 1024
_MAX_MACHO_BYTES = 2 * 1024 * 1024 * 1024

# ncmds is a 32-bit field; the walk is bounded by the buffer anyway, but a cap
# keeps a hostile header from dictating an iteration count.
_MAX_LOAD_COMMANDS = 65536

# nsects is a 32-bit field too, and every section record is now kept -- not
# only the GPU-named ones, because those are what a GPU section's extent has to
# be checked against. A 64 MiB load-command window holds over 800,000 records,
# so the retained list needs a bound of its own. Real images carry a few
# hundred sections.
_MAX_SECTIONS_PER_IMAGE = 65536

# ``struct fat_arch``: cputype, cpusubtype, offset, size, align -- five uint32.
_FAT_ARCH_SIZE = 20
_FAT_HEADER_SIZE = 8

# nfat_arch is a 32-bit field. Real universal binaries carry two to four
# slices; the cap stops a hostile header from naming four billion.
_MAX_FAT_ARCHS = 64


class MachoHostIngestPlugin:
    """Ingest plugin for macOS Mach-O host binaries with embedded GPU code."""

    name: str = "macho_host"
    supported_extensions: set[str] = {".dylib", ".bundle", ".so", ".o", ".metallib", ""}
    supported_magic_bytes: list[bytes] = list(_MACHO_MAGICS_ORDERED)

    def __init__(self) -> None:
        self._fatbin = FatbinIngestPlugin()
        self._clang_bundle = AmdClangBundleIngestPlugin()

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if this looks like a Mach-O carrying GPU code.

        Reads only the load-command window, and shares that scan with
        :meth:`extract` so the two agree.  A broad ``except Exception`` here
        used to turn any internal failure into "no GPU code in this file",
        which silently skipped genuine GPU binaries.
        """
        if len(content_head) < 4 or content_head[:4] not in _MACHO_MAGICS:
            return False
        return bool(self._gpu_sections(source_path))

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Walk sections, yielding one blob per recognized payload."""
        sections = self._gpu_sections(source_path)
        if not sections:
            return
        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read Mach-O file {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"Mach-O file {source_path} does not fit in memory") from exc

        budget = Budget(len(raw), what=f"Mach-O {source_path.name}", max_blobs=MAX_BLOBS_PER_ARTIFACT)

        for sec_name, sec_offset, sec_size in sections:
            # _gpu_sections has already checked this extent against the image
            # it came from and dropped anything that did not fit. read_slice
            # checks it once more against the bytes actually in hand: the size
            # used for validation came from stat(), and a file rewritten
            # between that call and this read can be shorter than it was. A
            # raw slice would truncate to whatever survived and emit it as if
            # it were the section.
            try:
                sec_data = read_slice(
                    raw,
                    sec_offset,
                    sec_size,
                    f"macho_host: {source_path.name} section {sec_name!r}",
                )
            except ExtractError as exc:
                logger.warning("macho_host: {}; skipping the section", exc)
                continue
            # One {} over .hex(), not four {:02x} over unpacked bytes: loguru
            # formats the message before any handler's catch= can intervene, so
            # a section of one to three bytes raised IndexError straight out of
            # this call. fatbin.py already logs its head this way.
            logger.debug(
                "Mach-O section {!r} at offset {} size {} starts {}",
                sec_name,
                sec_offset,
                sec_size,
                sec_data[:4].hex(),
            )
            for blob in self._dispatch_section_payload(
                sec_data,
                source_path=source_path,
                section_name=sec_name,
            ):
                budget.take(
                    len(blob.raw_bytes),
                    input_cost=input_cost_of(blob.container_metadata, len(blob.raw_bytes)),
                )
                yield blob

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _gpu_sections(self, path: Path) -> list[tuple[str, int, int]]:
        """Return this image's GPU sections, reading only its load commands."""
        try:
            size = path.stat().st_size
        except OSError as exc:
            logger.warning("macho_host: cannot stat {}: {}", path, exc)
            return []
        if size > _MAX_MACHO_BYTES:
            logger.warning(
                "macho_host: {} is {} bytes, past the {}-byte cap; not scanning it",
                path,
                size,
                _MAX_MACHO_BYTES,
            )
            return []
        try:
            with path.open("rb") as fh:
                magic = fh.read(4)
                if magic in _FAT_MAGICS:
                    return self._fat_sections(fh, size, magic, path)
                if magic in _THIN_MACHO_MAGICS:
                    return self._thin_sections(fh, size, offset=0, path=path)
                return []
        except ExtractError as exc:
            logger.warning("macho_host: {} has an unreadable header: {}", path, exc)
            return []
        except OSError as exc:
            logger.warning("macho_host: read failed for {}: {}", path, exc)
            return []

    def _fat_sections(self, fh: BinaryIO, file_size: int, magic: bytes, path: Path) -> list[tuple[str, int, int]]:
        """Return the GPU sections of every slice of a universal image.

        A fat file holds no code of its own -- it is a table of
        ``struct fat_arch`` records pointing at complete thin Mach-O images.
        Both fields we follow, ``offset`` and ``size``, come straight out of
        the file, so each is checked against the file's real length before we
        seek anywhere, and the slices are required to be disjoint: a table
        that aims every entry at the same bytes is how one file turns into an
        arbitrary multiple of itself.
        """
        endian = ">" if magic == b"\xca\xfe\xba\xbe" else "<"
        fh.seek(0)
        head = fh.read(_FAT_HEADER_SIZE)
        if len(head) < _FAT_HEADER_SIZE:
            return []
        nfat = unpack_at(head, 4, f"{endian}I", "Mach-O fat nfat_arch")[0]
        if nfat > _MAX_FAT_ARCHS:
            logger.warning(
                "macho_host: {} declares {} fat slices, past the {}-slice cap; reading the first {}",
                path,
                nfat,
                _MAX_FAT_ARCHS,
                _MAX_FAT_ARCHS,
            )
            nfat = _MAX_FAT_ARCHS
        table = fh.read(nfat * _FAT_ARCH_SIZE)
        table_end = _FAT_HEADER_SIZE + nfat * _FAT_ARCH_SIZE

        claimed = DisjointRanges()
        results: list[tuple[str, int, int]] = []
        for idx in range(len(table) // _FAT_ARCH_SIZE):
            _cputype, _cpusubtype, slice_off, slice_size, _align = unpack_at(
                table, idx * _FAT_ARCH_SIZE, f"{endian}5I", "Mach-O fat_arch"
            )
            if slice_size < 32 or slice_off < table_end or slice_off + slice_size > file_size:
                logger.warning(
                    "macho_host: {} fat slice {} claims [{}, {}) of a {}-byte file; skipping it",
                    path,
                    idx,
                    slice_off,
                    slice_off + slice_size,
                    file_size,
                )
                continue
            try:
                claimed.claim(slice_off, slice_size, f"{path.name} fat slice {idx}")
            except ExtractError as exc:
                logger.warning("macho_host: {}; skipping it", exc)
                continue
            # One level only: a slice must be a thin image, and _thin_sections
            # rejects anything that is not, so this cannot recurse.
            results.extend(self._thin_sections(fh, slice_size, offset=slice_off, path=path))
        return results

    def _thin_sections(self, fh: BinaryIO, limit: int, *, offset: int, path: Path) -> list[tuple[str, int, int]]:
        """Return the GPU sections of the thin image at *offset*, rebased to the file.

        *limit* is how many bytes belong to this image -- the whole file for a
        thin input, the slice length for one arch of a fat one.

        Every section that comes back has been checked against that image, so
        :meth:`detect` and :meth:`extract` see the same answer and neither can
        be handed an extent the file does not contain.
        """
        fh.seek(offset)
        head = fh.read(32)
        if len(head) < 32 or head[:4] not in _THIN_MACHO_MAGICS:
            return []
        endian = "<" if head[:4] in _LE_MACHO_MAGICS else ">"
        # sizeofcmds is the sixth uint32 of the header.
        sizeofcmds = unpack_at(head, 20, f"{endian}I", "Mach-O sizeofcmds")[0]
        window = min(32 + sizeofcmds, _MAX_LOAD_COMMAND_BYTES, limit)
        fh.seek(offset)
        raw = fh.read(window)

        try:
            sections = self._all_sections(raw)
        except ExtractError as exc:
            logger.warning("macho_host: {} has unreadable load commands: {}", path, exc)
            return []

        # mach_header_64 is 32 bytes and mach_header 28; the load commands
        # follow it and run for sizeofcmds bytes. Nothing before that point is
        # section content, so that is where a section's file extent may first
        # begin.
        header_size = 32 if head[:4] in _MACHO_64_MAGICS else 28
        sections = self._usable_sections(
            sections,
            image_size=limit,
            body_start=header_size + sizeofcmds,
            path=path,
        )
        if offset == 0:
            return sections
        # Offsets inside a slice are relative to the slice, not the file.
        return [(name, offset + sec_off, sec_size) for name, sec_off, sec_size in sections]

    def _all_sections(self, raw: bytes) -> list[tuple[str, int, int]]:
        """Return ``[(section_name, offset, size), ...]`` for *every* section
        record in a Mach-O image.

        Uses a direct struct walk so we don't need ``macholib`` on the
        fast path; the format is stable enough that the fixed-layout
        parser is reliable.

        Every section is returned rather than only the GPU-named ones, because
        :meth:`_usable_sections` has to know which bytes the rest of the image
        already accounts for: a GPU section header declaring an extent that
        reaches over its neighbour would otherwise emit the neighbour's
        contents under the GPU section's name.
        """
        if len(raw) < 32 or raw[:4] not in _THIN_MACHO_MAGICS:
            return []

        is_64 = raw[:4] in _MACHO_64_MAGICS
        # Detect endianness from the magic byte order.
        e = "<" if raw[:4] in _LE_MACHO_MAGICS else ">"

        # Mach-O header: magic cpu_type cpu_sub file_type ncmds size_cmds flags [reserved]
        hdr_fmt = f"{e}IIIIIII" + ("I" if is_64 else "")
        hdr_size = struct.calcsize(hdr_fmt)
        if len(raw) < hdr_size:
            return []
        hdr = unpack_at(raw, 0, hdr_fmt, "Mach-O header")
        ncmds = min(hdr[4], _MAX_LOAD_COMMANDS)

        results: list[tuple[str, int, int]] = []
        pos = hdr_size
        for _ in range(ncmds):
            if pos + 8 > len(raw):
                break
            cmd, cmdsize = unpack_at(raw, pos, f"{e}II", "Mach-O load command")
            # LC_SEGMENT = 1, LC_SEGMENT_64 = 0x19.
            if cmd in (1, 0x19):
                results.extend(self._walk_segment(raw, pos, is_lc_64=(cmd == 0x19), endian=e))
                if len(results) > _MAX_SECTIONS_PER_IMAGE:
                    logger.warning(
                        "macho_host: image declares more than {} sections; reading no further",
                        _MAX_SECTIONS_PER_IMAGE,
                    )
                    del results[_MAX_SECTIONS_PER_IMAGE:]
                    break
            if cmdsize == 0:
                break  # malformed
            pos += cmdsize
        return results

    @staticmethod
    def _walk_segment(raw: bytes, lc_pos: int, *, is_lc_64: bool, endian: str) -> Iterator[tuple[str, int, int]]:
        """Yield ``(sectname, offset, size)`` for every section in one
        segment load command."""
        # Segment command layout (after cmd + cmdsize):
        #   segname[16] vmaddr vmsize fileoff filesize maxprot initprot nsects flags
        # 32-bit: each of vmaddr, vmsize, fileoff, filesize is uint32; 64-bit: uint64
        if is_lc_64:
            seg_fmt = f"{endian}16sQQQQIIII"
        else:
            seg_fmt = f"{endian}16sIIIIIIII"
        seg_hdr_size = struct.calcsize(seg_fmt)
        header_total = 8 + seg_hdr_size  # cmd + cmdsize + segment fields
        if lc_pos + header_total > len(raw):
            return
        # seg[0] is the 16-byte segname, which this path does not need; the
        # section records below carry their own.
        seg = unpack_at(raw, lc_pos + 8, seg_fmt, "Mach-O segment command")
        nsects = seg[-2]

        # Section records follow the segment header.
        if is_lc_64:
            # struct section_64, 80 bytes:
            #   sectname[16] segname[16] addr:u64 size:u64
            #   offset align reloff nreloc flags reserved1 reserved2 reserved3  (8 x u32)
            sec_fmt = f"{endian}16s16sQQIIIIIIII"
        else:
            # struct section, 68 bytes: 16 + 16 + 9 x u32. This carried ten
            # u32s (72 bytes), so every record after index 0 in a 32-bit
            # LC_SEGMENT was read four bytes late -- a two-section image found
            # nothing, and a differently laid out one read a bogus
            # offset/size pair and emitted arbitrary file bytes as a blob.
            #   sectname[16] segname[16] addr size offset align reloff nreloc
            #   flags reserved1 reserved2  (9 x u32)
            sec_fmt = f"{endian}16s16sIIIIIIIII"
        sec_size = struct.calcsize(sec_fmt)

        sec_start = lc_pos + 8 + seg_hdr_size
        for idx in range(nsects):
            sec_pos = sec_start + idx * sec_size
            if sec_pos + sec_size > len(raw):
                return
            fields = unpack_at(raw, sec_pos, sec_fmt, "Mach-O section record")
            sectname = fields[0].rstrip(b"\x00").decode("ascii", errors="replace")
            # sectname, segname, addr, size, offset -- the same field order in
            # both records, only the width of addr and size differs, so the
            # tuple indices do not depend on is_lc_64.
            size = fields[3]
            offset = fields[4]
            yield sectname, int(offset), int(size)

    @staticmethod
    def _usable_sections(
        sections: list[tuple[str, int, int]],
        *,
        image_size: int,
        body_start: int,
        path: Path,
    ) -> list[tuple[str, int, int]]:
        """Return the GPU sections whose declared file extent this image can hold.

        ``offset`` and ``size`` are two uint fields of a section record, which
        is to say two numbers the input chose. Unchecked, they were read as a
        slice of the file, and a slice is forgiving in exactly the wrong way: a
        ``__compute`` section declaring ``[0, filesize)`` handed back the whole
        host image -- header, load commands, CPU code and all -- as one blob
        labelled Apple GPU machine code, and one declaring four gigabytes
        handed back whatever followed the offset, truncated to the end of the
        file, with nothing logged at any level. Both are fabrications: bytes
        that are not the section's contents, emitted under its name.

        Three things are required of an extent, each of them a property of the
        format rather than an arbitrary size ceiling -- a legitimately large
        section passes all three:

        * it starts at or after the end of the load commands, because the
          image's own header is not section content;
        * it ends within the image (the whole file, or the fat slice this image
          is);
        * it does not overlap any other section of the same image, GPU-named or
          not, so that no two records can be the source of the same bytes.

        A section that fails is skipped with a warning rather than aborting the
        walk, so one malformed record does not cost the sections around it.
        Sections with no file bytes are passed over rather than reported: a
        zero-length section is simply empty, and ``S_ZEROFILL`` (``__bss`` and
        friends) declares a size with ``offset`` 0, which the first rule
        already excludes.
        """
        spans: list[tuple[int, int, int]] = []
        fits: list[bool] = []
        for idx, (_name, sec_off, sec_size) in enumerate(sections):
            ok = sec_size > 0 and body_start <= sec_off <= image_size and sec_size <= image_size - sec_off
            fits.append(ok)
            if ok:
                spans.append((sec_off, sec_off + sec_size, idx))
        conflicted = conflicting_extents(spans)

        usable: list[tuple[str, int, int]] = []
        for idx, (name, sec_off, sec_size) in enumerate(sections):
            if not _is_gpu_section(name) or sec_size == 0:
                continue
            if sec_off < body_start:
                logger.warning(
                    "macho_host: {} puts section {!r} at offset {}, inside the image's own header and "
                    "load commands (which end at {}); those bytes are not section content, so it is skipped",
                    path,
                    name,
                    sec_off,
                    body_start,
                )
                continue
            if not fits[idx]:
                logger.warning(
                    "macho_host: {} declares section {!r} as [{}, {}) of a {}-byte image; the extent does "
                    "not fit, so it is skipped rather than truncated",
                    path,
                    name,
                    sec_off,
                    sec_off + sec_size,
                    image_size,
                )
                continue
            if idx in conflicted:
                logger.warning(
                    "macho_host: {} section {!r} claims [{}, {}), which another section of the same image "
                    "also claims; neither can be shown to own those bytes, so it is skipped",
                    path,
                    name,
                    sec_off,
                    sec_off + sec_size,
                )
                continue
            usable.append((name, sec_off, sec_size))
        return usable

    def _dispatch_section_payload(
        self,
        sec_data: bytes,
        *,
        source_path: Path,
        section_name: str,
    ) -> Iterator[GPUCodeBlob]:
        # Apple Metal shader sections carry raw AGX machine code (no embedded
        # container), so emit a vendor="apple" blob directly. target_arch is
        # left "unknown": pinning the exact AGX generation (G13..G16) needs a
        # cpu_subtype or metadata that these images do not always carry, and
        # guessing wrong is worse than saying nothing.
        if section_name in _APPLE_AGX_SECTIONS:
            yield GPUCodeBlob.from_bytes(
                sec_data,
                vendor="apple",
                target_arch="unknown",
                container_format="macho_metallib",
                source_artifact=source_path,
                extraction_path=[source_path.name, f"macho_section:{section_name}"],
                extraction_method="macho_host",
            )
            return

        fatbin_off = sec_data.find(FATBIN_MAGIC_LE)
        bundle_off = sec_data.find(CLANG_OFFLOAD_MAGIC)

        if fatbin_off != -1:
            for blob in self._fatbin.extract_from_bytes(
                sec_data[fatbin_off:],
                source_path=source_path,
                extraction_prefix=[source_path.name, f"macho_section:{section_name}"],
            ):
                yield self._own(blob)

        if bundle_off != -1:
            # In memory, for the reasons spelled out in
            # :mod:`gpu_extract.plugins.pe_host`: writing the payload to a
            # temporary file beside the input wrote into the directory being
            # scanned, died on a read-only one, and leaked the temp name into
            # the emitted ``extraction_path``.
            for blob in self._clang_bundle.extract_from_bytes(
                sec_data[bundle_off:],
                source_path=source_path,
                extraction_prefix=[source_path.name, f"macho_section:{section_name}"],
            ):
                yield self._own(blob)

    def _own(self, blob: GPUCodeBlob) -> GPUCodeBlob:
        """Stamp this plugin's name on a blob a delegate parser built.

        ``extraction_method`` is documented as "which plugin produced this",
        and the plugin the caller invoked is this one -- the fatbin and
        clang-bundle parsers are an implementation detail of how the section
        payload was read. Their name is kept in
        ``container_metadata["extraction_variant"]`` so nothing is lost.

        This does it after the fact because
        ``FatbinIngestPlugin.extract_from_bytes`` takes no
        ``extraction_method`` override; when it grows one, pass it instead.
        """
        blob.container_metadata.setdefault("extraction_variant", blob.extraction_method)
        blob.extraction_method = self.name
        return blob


def _is_gpu_section(name: str) -> bool:
    return name in _APPLE_AGX_SECTIONS or any(name.startswith(prefix) for prefix in _GPU_SECTION_PREFIXES)
