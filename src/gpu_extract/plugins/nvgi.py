# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for NVIDIA VBIOS / NVGI container images.

NVGI ("NVIDIA Generic Image") is the Ampere+ replacement for the legacy
``0x55AA`` PCI Option ROM convention. A VBIOS captured from a modern
NVIDIA card (Ampere through Blackwell) is a 1 MB file starting with the
ASCII signature ``"NVGI"``, typically holding two identical copies of
the image for flash-recovery resilience (the primary at offset ``0``
and a backup at an internal offset that is *not* the file mid-point —
0x60000 on the image this was written against) along with one or more
legacy PCI Option ROMs for VGA-BIOS backward compatibility.

This plugin parses the outer NVGI header, enumerates NPDS per-image
records, locates embedded PCI Option ROMs, and yields:

* one blob carrying the whole VBIOS image, with the parsed header
  fields and any board P/N and build strings in
  ``container_metadata``, and
* one ``host_x86_oprom`` blob per legacy PCI Option ROM, so the x86
  init stub can be handed to a stock x86 disassembler.

Detection has to look past offset 0.  A VBIOS *dumped off a card* is an
image file, and an image file starts with the legacy PCI Option ROM
``0x55AA`` signature; the ``NVGI`` header sits behind it.  Requiring the
magic at offset 0 meant the plugin could not detect the very artefact it
was written for -- and its own ``supported_extensions = {".rom"}`` was
dead weight, because ``detect`` never consulted it.  It now searches a
bounded window for the header, and parses relative to wherever the header
turned out to be.

The layout below was observed empirically on a single Tesla A100 80GB
PCIe VBIOS (``92.00.A0.00.05``). NVIDIA publishes
no format documentation for NVGI, so it is one data point, not a spec.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract._safe import Budget, DisjointRanges, u8, u16
from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

# A VBIOS carries a handful of legacy option ROMs for VGA-BIOS fallback -- four
# on the captured A100, and the PCI Firmware Specification gives no reason to
# expect many more. The 0x55AA signature is two bytes, so it turns up by chance
# roughly every 64 KiB of compressed payload; without a cap, a crafted 1 MiB
# image whose every 32-byte slot passes validation yielded 28,561 blobs and
# 3.5 GiB of output from 1 MiB of input.
_MAX_PCI_OPROMS = 8

# Likewise for the NPDS scan and the identifying-string sweep: both walk the
# whole file and keep a record per hit.
_MAX_NPDS_RECORDS = 256
_MAX_IDENTIFYING_STRINGS = 16

# A VBIOS image is 1 MiB; the NVGI header on the captured A100 sits within
# the first few tens of kilobytes of the option ROM that precedes it.  One
# mebibyte of window covers a whole image with room to spare and keeps
# detection to a single bounded read.
_DETECT_WINDOW = 1024 * 1024

# Refuse rather than read.  A ROM dump past this size is not a VBIOS.
_MAX_VBIOS_BYTES = 64 * 1024 * 1024

_PLUGIN_NAME = "nvgi_vbios"

_NVGI_MAGIC = b"NVGI"
_PCI_VENDOR_NVIDIA = 0x10DE
_NVGI_HEADER_MIN = 0x10
_PCI_OPROM_SIG = b"\x55\xaa"
_PCIR_TAG = b"PCIR"
_NPDS_TAG = b"NPDS"
_NPDE_TAG = b"NPDE"
_BIT_TAG = b"BIT\x00"


def _find_pci_oproms(data: bytes) -> list[dict]:
    """Locate legacy PCI Option ROMs embedded in the VBIOS.

    Each Option ROM begins with ``0x55 0xAA`` followed (per the PCI Firmware
    Specification) by a 1-byte sector count and a 16-bit pointer at offset
    ``0x18`` to a ``PCIR`` data structure. We validate both to avoid
    matching random 0x55AA byte sequences.

    Two images cannot occupy the same bytes, so a candidate overlapping one
    already accepted is a coincidental signature rather than a second ROM and
    is skipped. The count is capped as well: see :data:`_MAX_PCI_OPROMS`.
    """
    out: list[dict] = []
    claimed = DisjointRanges()
    for m in re.finditer(re.escape(_PCI_OPROM_SIG), data):
        off = m.start()
        if off + 0x1A > len(data):
            continue
        try:
            pcir_ptr = u16(data, off + 0x18, what="option ROM PCIR pointer")
            if pcir_ptr == 0 or off + pcir_ptr + 4 > len(data):
                continue
            if data[off + pcir_ptr : off + pcir_ptr + 4] != _PCIR_TAG:
                continue
            sector_count = u8(data, off + 2, "option ROM sector count")
            img_size = sector_count * 512
            if img_size == 0 or off + img_size > len(data):
                # ROM size implausible; ignore.
                continue
            # The PCIR record continues past the 4-byte tag; the old bounds
            # check only covered the tag itself, so a PCIR landing in the last
            # few bytes of the file read off the end.
            vendor_id = u16(data, off + pcir_ptr + 4, what="option ROM vendor id")
            device_id = u16(data, off + pcir_ptr + 6, what="option ROM device id")
        except ExtractError:
            continue
        code_type = data[off + pcir_ptr + 0x14] if off + pcir_ptr + 0x14 < len(data) else 0
        try:
            claimed.claim(off, img_size, "PCI option ROM")
        except ExtractError:
            logger.debug("nvgi: option ROM candidate at 0x{:x} overlaps an accepted image; skipping", off)
            continue
        out.append(
            {
                "offset": off,
                "size_bytes": img_size,
                "pci_vendor_id": vendor_id,
                "pci_device_id": device_id,
                "pcir_code_type": code_type,
                "sector_count": sector_count,
            }
        )
        if len(out) >= _MAX_PCI_OPROMS:
            logger.warning(
                "nvgi: stopping the option-ROM scan at the {} -image cap; "
                "a real VBIOS carries no more than a handful",
                _MAX_PCI_OPROMS,
            )
            break
    return out


def _parse_npds_records(data: bytes) -> list[dict]:
    """Walk every ``NPDS`` (NV PCIR Data Structure) record in *data*.

    NPDS is NVIDIA's PCIR-equivalent per-image header. The field layout
    is undocumented, so we record the raw 32-byte window at each marker
    rather than guessing at it; a consumer that knows the layout can
    decode it without re-locating the marker.
    """
    out: list[dict] = []
    for m in re.finditer(re.escape(_NPDS_TAG), data):
        off = m.start()
        rec = data[off : off + 32]
        out.append({"offset": off, "raw_hex": rec.hex()})
        if len(out) >= _MAX_NPDS_RECORDS:
            logger.warning("nvgi: stopping the NPDS scan at the {}-record cap", _MAX_NPDS_RECORDS)
            break
    return out


def _find_bit_table_strings(data: bytes) -> list[str]:
    """Pull plausible identifying strings near the BIT (BIOS Information
    Table) markers.

    BIT lives inside the legacy PCI Option ROM region and lists the
    canonical TOC pointers for the VBIOS. The board's printable
    identifiers (P/N, build date, build host) live in nearby data
    structures — we record a small, keyword-filtered set of ASCII runs
    so the board a VBIOS came off can be named from the blob's metadata
    alone.
    """
    seen: set[str] = set()
    dedup: list[str] = []
    # Scan the whole file for VBIOS identifiers — they may live outside
    # the BIT-adjacent region (e.g., further out in the ROM data
    # section). Restrict to plausibly-meaningful identifiers via
    # keyword hints so we don't capture every ASCII run in the file.
    for match in re.finditer(rb"[\x20-\x7e]{8,80}", data):
        s = match.group(0).decode("ascii", errors="replace")
        lower = s.lower()
        if any(
            hint in lower
            for hint in (
                "nvidia",
                "tesla",
                "geforce",
                "rtx",
                "quadro",
                "900-",
                "p/n",
                " rev ",
                "version ",
                "2020",
                "2021",
                "2022",
                "2023",
            )
        ):
            # De-dup, preserve order, cap.
            if s in seen:
                continue
            seen.add(s)
            dedup.append(s)
            if len(dedup) >= _MAX_IDENTIFYING_STRINGS:
                break
    return dedup


def _nvgi_header_is_plausible(data: bytes, offset: int) -> bool:
    """Corroborate an ``NVGI`` magic with a second field.

    Four bytes is a weak signal: any file whose first four characters happen
    to be those letters was claimed and reported as a VBIOS, with the whole
    input returned as the blob. A real header carries an image-table offset
    that must land inside the image, and the NVIDIA PCI vendor id at 0x0c.
    Requiring one of those to hold costs nothing on a genuine image.
    """

    end = offset + _NVGI_HEADER_MIN
    if len(data) < end:
        return False

    image_table_offset = struct.unpack_from("<I", data, offset + 4)[0]
    vendor_word = struct.unpack_from("<I", data, offset + 0x0C)[0]

    # The vendor id is interleaved into that word on the images observed, so
    # match its low half rather than the whole thing.
    if (vendor_word & 0xFFFF) == _PCI_VENDOR_NVIDIA:
        return True

    # Otherwise the image table has to point somewhere real: past the header
    # and inside the file.
    return _NVGI_HEADER_MIN <= image_table_offset < max(len(data), 1)


class NvgiVbiosIngestPlugin:
    """Ingest plugin for NVIDIA NVGI VBIOS containers.

    Detection is by magic — the four bytes ``"NVGI"``, at offset 0 or
    behind the legacy option ROM a dumped image begins with — so it can
    never false-positive on a cubin / fatbin / Falcon / RISC-V GSP file.
    Extraction yields one blob holding the whole VBIOS image plus one
    host-x86 blob per embedded legacy PCI Option ROM.
    """

    name: str = _PLUGIN_NAME
    supported_extensions: set[str] = {".rom"}
    supported_magic_bytes: list[bytes] = [_NVGI_MAGIC, _PCI_OPROM_SIG]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` when an ``NVGI`` header is present near the front.

        The cheap answer first: a raw NVGI image starts with the magic.  A
        dumped ``.rom`` does not -- it starts with ``0x55AA``, and the NVGI
        header follows the option ROM -- so for those, and for anything the
        caller named ``.rom``, a single bounded read looks for the header
        rather than demanding it be first.  Nothing else opens the file.
        """
        if content_head[:4] == _NVGI_MAGIC:
            return _nvgi_header_is_plausible(content_head, 0)
        if content_head[:2] != _PCI_OPROM_SIG and source_path.suffix.lower() not in self.supported_extensions:
            return False
        # The search branch has to corroborate too. Accepting four ASCII bytes
        # found anywhere in a megabyte is not evidence of anything: it claimed a
        # CSV, a PNG with the letters in a tEXt chunk, and a run of zeros with
        # them planted at offset 2000. The offset-0 branch above was checked and
        # this one was not, which is the whole defect.
        found = self._find_nvgi_offset(source_path)
        if found is None:
            return False
        try:
            with source_path.open("rb") as fh:
                fh.seek(found)
                header = fh.read(_NVGI_HEADER_MIN)
        except OSError:
            return False
        return _nvgi_header_is_plausible(header, 0)

    @staticmethod
    def _find_nvgi_offset(source_path: Path) -> int | None:
        """Return the offset of the first ``NVGI`` header, or ``None``.

        Reads at most :data:`_DETECT_WINDOW` bytes, so this stays as cheap as
        :mod:`gpu_extract.base` says ``detect`` must be even when pointed at
        something far larger than a VBIOS.
        """
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            logger.warning("nvgi: cannot stat {}: {}", source_path, exc)
            return None
        if size > _MAX_VBIOS_BYTES:
            logger.warning(
                "nvgi: {} is {} bytes, past the {}-byte VBIOS cap; not scanning it",
                source_path,
                size,
                _MAX_VBIOS_BYTES,
            )
            return None
        try:
            with source_path.open("rb") as fh:
                window = fh.read(_DETECT_WINDOW)
        except OSError as exc:
            logger.warning("nvgi: read failed for {}: {}", source_path, exc)
            return None
        found = window.find(_NVGI_MAGIC)
        return found if found >= 0 else None

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        try:
            # The VBIOS bound detect() already applies, not a separate
            # general-purpose one: a 2 GiB "VBIOS" is not a VBIOS, and having
            # extract() accept 32x what detect() will look at made the pair
            # disagree about what this plugin is even for.
            if source_path.stat().st_size > _MAX_VBIOS_BYTES:
                logger.warning("nvgi: {} is past the {}-byte VBIOS cap", source_path, _MAX_VBIOS_BYTES)
                return
            data = source_path.read_bytes()
        except OSError as exc:
            logger.warning("nvgi: read failed for {}: {}", source_path, exc)
            return
        except MemoryError as exc:
            logger.warning("nvgi: {} did not fit in memory: {}", source_path, exc)
            return

        nvgi_markers = [m.start() for m in re.finditer(re.escape(_NVGI_MAGIC), data)]
        if not nvgi_markers:
            logger.warning("nvgi: {} carries no NVGI header", source_path)
            return
        # A dumped ROM leads with its legacy option ROM, so the header is not
        # necessarily at zero and every field below is read relative to it.
        nvgi_off = nvgi_markers[0]

        # detect() applies this test, but only to the 1 KiB head it is given.
        # A magic sitting past that head reaches extract() unexamined, and four
        # bytes is a weak enough signal that the whole file came back as a
        # VBIOS on the strength of them. Re-check on the buffer we actually
        # have: the same test, now with the bytes to run it against.
        if not _nvgi_header_is_plausible(data, nvgi_off):
            logger.warning(
                "nvgi: {} carries an NVGI magic at {} that no second field corroborates; " "no blob emitted",
                source_path,
                nvgi_off,
            )
            return

        # Header fields observed on the captured A100 VBIOS.  These are
        # NVIDIA-internal layout; we surface them as opaque values for
        # later inspection rather than promising semantic meaning.
        header_end = nvgi_off + 28
        image_table_offset = struct.unpack_from("<I", data, nvgi_off + 4)[0] if len(data) >= header_end else 0
        # The 0x10de vendor id appears at offset 0x0c interleaved with
        # chip-revision bits; capturing the dword preserves it.
        vendor_word = struct.unpack_from("<I", data, nvgi_off + 0x0C)[0] if len(data) >= header_end else 0

        # Total emitted bytes are budgeted against the input size: the VBIOS
        # blob itself plus its option ROMs, not an unbounded multiple of them.
        budget = Budget(len(data), what=f"nvgi {source_path.name}")

        npds = _parse_npds_records(data)
        oproms = _find_pci_oproms(data)
        strings = _find_bit_table_strings(data)

        # Dual-image detection: NVIDIA Ampere+ VBIOSes commonly ship
        # two identical copies for flash-recovery resilience. The
        # primary is at offset 0 and the backup is at an internal
        # offset (observed at 0x60000 on the captured A100 — not
        # necessarily the file mid-point). Detect by checking whether
        # any non-zero NVGI offset begins a byte-identical replica of
        # the primary image's first 0x2000 bytes.
        is_dual_copy = False
        if len(nvgi_markers) >= 2:
            # Use a 4 KB head window. The very first bytes match across
            # both copies (same NVGI header + table) but the dynamic
            # content diverges by ~4 KB into each image; ``4 KB`` is the
            # sweet-spot that confirms structural identity without
            # demanding bit-exact duplication of mutable regions.
            head = data[nvgi_off : nvgi_off + 0x1000]
            for m in nvgi_markers[1:]:
                if data[m : m + len(head)] == head:
                    is_dual_copy = True
                    break

        common_meta = {
            "container_format_family": "vbios",
            "format": "nvgi",
            "blob_size_bytes": len(data),
            "nvgi_header_offset": nvgi_off,
            "image_table_offset": f"0x{image_table_offset:08x}",
            "vendor_word_at_0x0c": f"0x{vendor_word:08x}",
            "nvgi_marker_count": len(nvgi_markers),
            "nvgi_marker_offsets": [f"0x{m:x}" for m in nvgi_markers],
            "npds_record_count": len(npds),
            "pci_oprom_count": len(oproms),
            "is_dual_copy": is_dual_copy,
        }
        if strings:
            common_meta["identifying_strings"] = strings

        logger.info(
            "nvgi: {} ({} bytes, {} NVGI marker(s), {} NPDS, {} PCI ROM, dual_copy={})",
            source_path.name,
            len(data),
            len(nvgi_markers),
            len(npds),
            len(oproms),
            is_dual_copy,
        )

        # Yield the VBIOS image itself. There is no GPU-instruction-set
        # "code" inside a VBIOS — the bulk of the content is tables,
        # init-time register writes, and embedded firmware loaders — so
        # the bytes are handed back whole rather than carved up, tagged
        # vendor=nvidia/target_arch=vbios. The parsed header lives in
        # container_metadata; nothing here interprets the tables.
        budget.take(len(data))
        yield GPUCodeBlob.from_bytes(
            data,
            vendor="nvidia",
            target_arch="vbios",
            container_format="nvgi",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method=_PLUGIN_NAME,
            container_metadata={**common_meta, "extraction_variant": "vbios_image"},
        )

        # Yield one blob per embedded legacy PCI Option ROM. These contain
        # an x86 INT13 boot stub for VGA-BIOS fallback. Stock Ghidra (or
        # any x86 disassembler) can analyze them once extracted.
        for i, op in enumerate(oproms):
            payload = data[op["offset"] : op["offset"] + op["size_bytes"]]
            budget.take(len(payload))
            meta = {
                "container_format_family": "vbios",
                "format": "pci_option_rom_legacy",
                "parent_container": "nvgi",
                "parent_path": source_path.name,
                "offset_in_parent": op["offset"],
                "size_bytes": op["size_bytes"],
                "pci_vendor_id": f"0x{op['pci_vendor_id']:04x}",
                "pci_device_id": f"0x{op['pci_device_id']:04x}",
                "pcir_code_type": op["pcir_code_type"],
                # ``extraction_method`` names the plugin, so the variant that
                # produced these particular bytes is recorded here instead of
                # being appended to it.
                "extraction_variant": "pci_oprom",
            }
            yield GPUCodeBlob.from_bytes(
                payload,
                vendor="nvidia",
                target_arch="host_x86_oprom",
                container_format="pci_option_rom",
                source_artifact=source_path,
                extraction_path=[
                    source_path.name,
                    f"pci_oprom[{i}]@0x{op['offset']:x}",
                ],
                extraction_method=_PLUGIN_NAME,
                container_metadata=meta,
            )


__all__ = ["NvgiVbiosIngestPlugin"]
