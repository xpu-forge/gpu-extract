# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for NVIDIA Falcon (FUC) firmware blobs.

Falcon is the 32-bit little-endian microcontroller embedded in NVIDIA
GPUs. Its firmware ships as raw .bin blobs inside the GPU VBIOS or
extracted from ``/lib/firmware/nvidia/`` on Linux installs.

This plugin recognizes Falcon firmware in two flavours:

1. **Heavy-Secure (HS) container** — used by R535+ NVIDIA firmware for
   booter_load / booter_unload / bootloader. 24-byte header starting
   with magic ``0x000010DE`` (NVIDIA vendor ID), inner section table at
   offset ``0x18``, signature blob, then the encrypted body. The
   plugin parses the header and section table, so the code/data layout
   is recorded even when the body itself is HS-encrypted and cannot be
   disassembled without the per-chip-family secret key.

2. **Raw FUC firmware** — older blobs with no container header. These
   are handed back as-is; the ``Falcon:LE:32:fuc{4,5}`` Sleigh
   languages will disassemble them.

Falcon firmware is worth pulling out because it handles the security
engine (SEC2), the GSP boot path, and signed-firmware verification —
code that runs before and beneath anything the host can see.
"""

from __future__ import annotations

import collections
import math
import re
import struct
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract.types import GPUCodeBlob

_FALCON_EXTENSIONS: set[str] = {".fuc", ".fuc5", ".fucbin"}

# Filename patterns that are strong indicators of Falcon firmware.
# Matches NVIDIA's documented /lib/firmware/nvidia/ layout where
# blobs are named gsp_<id>.bin, gsp_log_<id>.bin, sec2_<id>.bin,
# acr_unload_<id>.bin, etc. Plus the VBIOS-extracted naming
# (nv<chip>.fuc, fuc<core>_<id>.bin).
_FALCON_FILENAME_PATTERNS: list[re.Pattern[str]] = [
    # /lib/firmware/nvidia/<driver>/<role>_<chip>.bin flat layout
    re.compile(r"^gsp[_-]"),
    re.compile(r"^sec2[_-]"),
    re.compile(r"^pmu[_-]"),
    re.compile(r"^acr[_-]"),
    re.compile(r"^nvdec[_-]"),
    re.compile(r"^nvenc[_-]"),
    re.compile(r"^msvld[_-]"),
    re.compile(r"^msppp[_-]"),
    re.compile(r"^mspdec[_-]"),
    re.compile(r"^ofa[_-]"),
    re.compile(r"^fuc\d_"),
    re.compile(r"\.fuc[45]?$"),
    # /lib/firmware/nvidia/<chip>/gsp/ per-chip layout introduced
    # with the R535+ driver line — booter_load / booter_unload /
    # bootloader are the Falcon HS signed-firmware loaders that
    # bring up the larger GSP firmware. They run on the SEC2
    # Falcon (fuc5) before GSP takes over.
    re.compile(r"^booter[_-]"),
    re.compile(r"^bootloader[_-]"),
    # /lib/firmware/nvidia/<chip>/gr/ Falcon firmware
    re.compile(r"^fecs[_-]"),
    re.compile(r"^gpccs[_-]"),
    # /lib/firmware/nvidia/<chip>/acr/ — Access Controlled Region
    # loaders (Falcon HS)
    re.compile(r"^ucode_(asb|ahesasc|unload)"),
    re.compile(r"^unload_bl"),
    # Standalone .bin under /sw_*.bin in /gr/ — also Falcon data
    re.compile(r"^sw_(nonctx|bundle_init|ctx|method_init|veid_bundle_init)"),
]

# Sane caps. Falcon firmware blobs typically range from a few KB
# (early PMU) to several MB (modern GSP). Smaller than ~256B is
# almost certainly not Falcon firmware; larger than the ceiling is not
# firmware at all, and the whole file would otherwise be read into memory
# and emitted as one blob on the strength of its name alone. Both are
# refusals -- the ceiling used to log a warning and then do it anyway.
_MIN_REASONABLE_SIZE = 256
_MAX_REASONABLE_SIZE = 64 * 1024 * 1024  # 64 MB ceiling

# Heavy-Secure container header layout, observed identically across
# booter_load / booter_unload / bootloader-535.113.01.bin on real A100
# firmware. NVIDIA publishes no layout for this container, so the
# offsets below are empirical:
#
#   0x00  magic (u32)        = 0x000010DE (NVIDIA vendor ID, little-endian)
#   0x04  version (u32)      = 0x00000001
#   0x08  image_size (u32)
#   0x0C  header_size (u32)  = 0x18
#   0x10  code_size (u32)
#   0x14  base_addr (u32)    (Falcon load address)
#   0x18..header_size+N×12   inner section table: (offset, size, flags) entries
#
# Encrypted body has Shannon entropy ≥ 7.5 bits/byte. The blob is
# still emitted whole in that case, but with
# container_format="falcon_hs_encrypted" so a caller knows the bytes
# are ciphertext and disassembling them would produce garbage.
_HS_MAGIC = 0x000010DE
_HS_HEADER_SIZE = 0x18
_HS_ENCRYPTED_ENTROPY = 7.5


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    freq = collections.Counter(data)
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def _is_hs_container(data: bytes) -> bool:
    """Return True if *data* matches the Falcon Heavy-Secure container
    header layout (magic + version + sensible size fields)."""
    if len(data) < _HS_HEADER_SIZE:
        return False
    if struct.unpack_from("<I", data, 0)[0] != _HS_MAGIC:
        return False
    if struct.unpack_from("<I", data, 4)[0] != 1:
        return False
    image_size = struct.unpack_from("<I", data, 8)[0]
    header_size = struct.unpack_from("<I", data, 0x0C)[0]
    if header_size != _HS_HEADER_SIZE:
        return False
    # Image size should not radically exceed the on-disk blob length
    # (allow small padding); guard against false positives where four
    # bytes coincide with 0x10de but no real container follows.
    return bool(image_size <= len(data) + 1024)


def _parse_hs_container(data: bytes) -> dict:
    """Decode the Heavy-Secure header + inner section table.

    Returns a dict suitable for attaching to ``GPUCodeBlob.container_metadata``.
    """
    image_size, header_size = struct.unpack_from("<II", data, 8)
    code_size, base_addr = struct.unpack_from("<II", data, 0x10)
    sections: list[dict[str, int]] = []
    # Inner section entries are 12-byte (offset, size, flags) triples
    # immediately after the outer header. The descriptor region ends
    # where the first section's data begins — so once ``cursor`` would
    # advance past the first section's offset, every subsequent
    # "entry" is just signed/encrypted body bytes reinterpreted as
    # garbage triples. Stop there.
    cursor = _HS_HEADER_SIZE
    first_section_off: int | None = None
    for _ in range(8):  # generous cap — observed at most 3 entries
        if cursor + 12 > len(data):
            break
        if first_section_off is not None and cursor >= first_section_off:
            break
        off, size, flags = struct.unpack_from("<III", data, cursor)
        if off == 0 and size == 0 and flags == 0:
            break
        # Sanity-bound: a real section offset stays inside the image
        # and a real size is non-negative and not multi-GB.  Anything
        # that fails this is body-bytes noise, not a section entry.
        if off > image_size or size > image_size:
            break
        sections.append({"offset": off, "size": size, "flags": flags})
        if first_section_off is None or off < first_section_off:
            first_section_off = off
        cursor += 12

    # Probe the body's entropy on the first 8 KB to classify "encrypted"
    # vs "plaintext". The answer is recorded in container_metadata so a
    # caller can decide whether disassembly is worth attempting.
    body_off = max(cursor, _HS_HEADER_SIZE + len(sections) * 12)
    body = data[body_off : body_off + 8192]
    entropy = _shannon_entropy(body)

    return {
        "format": "falcon_hs_container",
        "magic": f"0x{_HS_MAGIC:08x}",
        "version": 1,
        "image_size_bytes": image_size,
        "code_size_bytes": code_size,
        "base_addr": f"0x{base_addr:08x}",
        "header_size_bytes": header_size,
        "section_table": sections,
        "body_offset_bytes": body_off,
        "body_entropy_bits_per_byte": round(entropy, 3),
        "body_encrypted": entropy >= _HS_ENCRYPTED_ENTROPY,
    }


#: Container magics that are definitively not Falcon firmware. A raw Falcon
#: image has no header of its own, so the only way to keep the filename
#: patterns below from claiming arbitrary files is to rule out what the bytes
#: obviously are.
_NOT_FIRMWARE_MAGICS: tuple[bytes, ...] = (
    b"\x7fELF",
    b"MZ",
    b"\x89PNG",
    b"\x1f\x8b",  # gzip
    b"PK\x03\x04",  # zip / docx / jar
    b"%PDF",
    b"\xff\xd8\xff",  # jpeg
    b"GIF8",
    b"\xca\xfe\xba\xbe",  # Mach-O fat / Java class
    b"\xcf\xfa\xed\xfe",  # Mach-O 64
    b"BZh",
    b"\xfd7zXZ",  # xz
    b"OggS",
    b"RIFF",
    b"SQLite",
)


def _looks_like_firmware(data: bytes) -> bool:
    """Reject bytes that are obviously not compiled microcontroller code.

    Falcon firmware carries no magic, so the filename patterns below are the
    only positive signal there is. That is far too weak on its own: it made
    this plugin claim a PNG, a CSV, a JSON config, a Markdown file and four
    kilobytes of zeros, and report each of them as ``fuc5`` firmware through
    the public API. A filename is a hint, not evidence.

    This does not attempt to prove the bytes *are* Falcon code -- nothing can,
    short of disassembling them. It rules out the things they demonstrably are
    not, which is enough to stop the fabrication.
    """

    if not data:
        return False
    if data.startswith(_NOT_FIRMWARE_MAGICS):
        return False

    # Sample the head, the middle and the tail, not just the front. A file that
    # is plausible for one kilobyte and then holds a PNG and a megabyte of zeros
    # passed a head-only check and came back as a 1 MB "firmware" blob.
    if len(data) <= 12288:
        window = data
    else:
        middle = len(data) // 2
        window = data[:4096] + data[middle : middle + 4096] + data[-4096:]

    # Compiled code is not text. JSON, CSV, Markdown and logs all are.
    printable = sum(1 for b in window if 0x20 <= b < 0x7F or b in (0x09, 0x0A, 0x0D))
    if printable / len(window) > 0.90:
        return False

    # Nor is it a single repeated byte. All-zero padding and 0xFF-erased flash
    # both land here.
    if len(set(window)) < 16:
        return False

    return True


class FalconIngestPlugin:
    """Ingest plugin for NVIDIA Falcon firmware blobs.

    Detection is conservative — extension OR filename-pattern match.
    Content-only detection (recognizing Falcon by examining the first
    instruction bytes) is intentionally avoided because Falcon code
    starts with no magic, and false-positives from random 32-bit LE
    binaries would be too noisy.
    """

    name: str = "falcon"
    supported_extensions: set[str] = _FALCON_EXTENSIONS
    # No fixed magic prefix; detection is via extension / filename
    # pattern.
    supported_magic_bytes: list[bytes] = []

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        # A dedicated Falcon extension is unambiguous -- nothing else is named
        # .fuc -- but the bytes still have to be plausible, so a mislabelled
        # file is declined rather than reported as firmware.
        suffix = source_path.suffix.lower()
        if suffix in _FALCON_EXTENSIONS:
            return _looks_like_firmware(content_head)
        # Content sniff: reject ELF (0x7f 'E' 'L' 'F'). R535+ ships GSP
        # firmware as a RISC-V relocatable ELF named ``gsp_<chip>.bin``
        # / ``gsp-<ver>.bin``; without this guard the filename pattern
        # ``^gsp[_-]`` below would mis-classify it as Falcon, and a
        # disassembler would try Falcon:LE:32:fuc5 on RISC-V bytes.
        if content_head[:4] == b"\x7fELF":
            return False
        # The filename patterns below match NVIDIA's firmware naming, but a
        # name proves nothing on its own: anything called pmu_*.png or
        # acr-*.csv matched too. Require the content to be plausible as well.
        name = source_path.name.lower()
        if not any(pat.search(name) for pat in _FALCON_FILENAME_PATTERNS):
            return False
        return _looks_like_firmware(content_head)

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        # Checked from the directory entry, before the read: the point of the
        # ceiling is not to read the file at all.
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            logger.warning("falcon: cannot stat {}: {}", source_path, exc)
            return

        if size < _MIN_REASONABLE_SIZE:
            logger.warning(
                "falcon: {} too small to be Falcon firmware ({} bytes)",
                source_path,
                size,
            )
            return
        if size > _MAX_REASONABLE_SIZE:
            logger.warning(
                "falcon: {} is {} bytes, past the {}-byte ceiling for Falcon firmware; not extracting it",
                source_path,
                size,
                _MAX_REASONABLE_SIZE,
            )
            return

        try:
            data = source_path.read_bytes()
        except OSError as exc:
            logger.warning("falcon: read failed for {}: {}", source_path, exc)
            return
        except MemoryError as exc:
            logger.warning("falcon: {} does not fit in memory: {}", source_path, exc)
            return

        # detect() only ever saw the first kilobyte, and the head is not the
        # file. Re-check what we are actually about to emit -- extract() is
        # reachable directly, since the package documents iter_plugins() plus
        # detect() as a supported loop.
        if not _looks_like_firmware(data):
            logger.warning(
                "falcon: {} does not look like firmware once read in full; no blob emitted",
                source_path,
            )
            return

        # The file can have grown between the stat and the read; the ceiling is
        # what was promised, so it is what is enforced.
        if len(data) > _MAX_REASONABLE_SIZE:
            logger.warning(
                "falcon: {} grew to {} bytes past the {}-byte ceiling while being read; not extracting it",
                source_path,
                len(data),
                _MAX_REASONABLE_SIZE,
            )
            return
        size = len(data)
        if size < _MIN_REASONABLE_SIZE:
            logger.warning(
                "falcon: {} too small to be Falcon firmware ({} bytes)",
                source_path,
                size,
            )
            return

        # Heuristic variant inference. fuc5 is the dominant modern form
        # (Volta+ Falcon cores; GSP runs on fuc5). fuc4 is pre-Volta.
        # Filename hints from envytools' nvbios output:
        target_arch = self._guess_variant(source_path.name)

        # Path A: Heavy-Secure container — parse the header and inner
        # section table so the load address, code size and encryption
        # state are recorded.  The blob carries the whole file either
        # way; when the body is encrypted (entropy >= 7.5) the
        # container_format says so, so the bytes are not mistaken for
        # disassemblable code.
        if _is_hs_container(data):
            meta = _parse_hs_container(data)
            meta["container_format_family"] = "falcon"
            meta["blob_size_bytes"] = size
            meta["variant_guess_basis"] = "hs_container_header"
            meta["extraction_variant"] = "falcon_hs"
            logger.info(
                "falcon: {} HS container — image_size={}, code_size={}, base_addr={}, body_entropy={:.2f} ({})",
                source_path.name,
                meta["image_size_bytes"],
                meta["code_size_bytes"],
                meta["base_addr"],
                meta["body_entropy_bits_per_byte"],
                "encrypted" if meta["body_encrypted"] else "plaintext",
            )
            yield GPUCodeBlob.from_bytes(
                data,
                # Falcon is a microcontroller on NVIDIA silicon, so the silicon
                # vendor is nvidia. Which core it is stays in container_format
                # and target_arch ("falcon_hs_container", "fuc5"), which
                # already carry the distinction; "falcon" was never a vendor.
                vendor="nvidia",
                target_arch=target_arch,
                container_format=("falcon_hs_encrypted" if meta["body_encrypted"] else "falcon_hs_container"),
                source_artifact=source_path,
                extraction_path=[source_path.name],
                # The field says which plugin produced the blob. The HS-vs-raw
                # path is a sub-variant and lives in container_metadata.
                extraction_method=self.name,
                container_metadata=meta,
            )
            return

        # Path B: raw FUC firmware with no outer container — yield the
        # bytes as-is; they are already Falcon code.
        logger.info(
            "falcon: {} ({} bytes, target_arch={}, language=Falcon:LE:32:{}) — raw FUC",
            source_path.name,
            size,
            target_arch,
            target_arch,
        )

        yield GPUCodeBlob.from_bytes(
            data,
            vendor="nvidia",
            target_arch=target_arch,
            container_format="falcon_fuc_raw",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method=self.name,
            container_metadata={
                "container_format_family": "falcon",
                "blob_size_bytes": size,
                "variant_guess_basis": "filename_heuristic",
                "extraction_variant": "falcon_raw",
            },
        )

    @staticmethod
    def _guess_variant(filename: str) -> str:
        """Map filename hints to fuc4 / fuc5.

        Falcon variants differ in the size of the address space and a
        few instructions. fuc5 (Volta+) is the modern default; fuc4
        covers Fermi through Pascal. This is a guess from the filename
        and nothing more: ``container_metadata["variant_guess_basis"]``
        records how it was reached so a caller can override it.
        """
        lower = filename.lower()
        if "fuc4" in lower or "_fuc4" in lower:
            return "fuc4"
        if "fuc5" in lower or "_fuc5" in lower:
            return "fuc5"
        # GSP didn't exist before Turing → if filename mentions gsp,
        # it's fuc5.
        if "gsp" in lower:
            return "fuc5"
        # Default to fuc5 (modern). Maxwell/Pascal-era firmware is
        # fuc4, and nothing in the filename says so -- a caller that
        # knows better has to correct target_arch itself.
        return "fuc5"


__all__ = ["FalconIngestPlugin"]
