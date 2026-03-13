# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for SPIR-V modules.

SPIR-V is the Khronos-standard intermediate representation used by
Vulkan, OpenCL, and Intel-oneAPI / SYCL compilers.  File layout is
word-oriented (always 4-byte words, endianness encoded by the magic)::

    word 0      magic       0x07230203 (little-endian) or
                            0x03022307 (big-endian, rare in practice)
    word 1      version     high byte unused; next three bytes = major.minor
    word 2      generator   toolchain/tool identifier
    word 3      bound       max SSA id + 1
    word 4      schema      reserved; 0 today
    words 5..   instructions, each:
                    word 0   (word_count << 16) | opcode
                    words 1..word_count-1   operands

We only need enough of the instruction stream to find ``OpEntryPoint``
opcodes (opcode 15), which carry an execution-model ID plus a
null-terminated name in UTF-8, padded to a word boundary.  Anything
else is opaque to us.

A string literal is packed four characters per *word*, the first
character in the word's low-order byte.  That makes the file byte
order the character order in a little-endian module and the reverse
of it, within each word, in a big-endian one -- so a big-endian
module has to be un-swapped word by word before the name reads as
anything.  Slicing the raw file bytes turned ``my_kernel`` into
``k_ymenre``.

Like PTX and TensorRT, this package has no SPIR-V disassembler, so we
emit a record-only :class:`GPUCodeBlob` keyed by ``container_format =
"spirv"``.  The entry-point names go into ``container_metadata`` so a
consumer can fingerprint the module without re-parsing it.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

SPIRV_MAGIC_LE = 0x07230203
SPIRV_MAGIC_BE = 0x03022307
HEADER_WORDS = 5
HEADER_BYTES = HEADER_WORDS * 4
OP_ENTRY_POINT = 15


# Refuse rather than die. A bare read_bytes() on a huge sparse file raises
# MemoryError, which is not an ExtractError, so it escapes extract_blobs()
# and ends the caller's directory sweep on the first bad file. The hardened
# plugins here all cap before they read; these were the stragglers.
_MAX_SPIRV_BYTES = 268435456


class SpirvIngestPlugin:
    """Ingest plugin for ``.spv`` SPIR-V modules (record-only)."""

    name: str = "spirv"
    supported_extensions: set[str] = {".spv"}
    supported_magic_bytes: list[bytes] = [
        b"\x03\x02\x23\x07",  # LE
        b"\x07\x23\x02\x03",  # BE
    ]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if ``content_head`` starts with a SPIR-V magic."""
        if len(content_head) < 4:
            return False
        return content_head[:4] in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03")

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Parse the header + entry-point instructions."""
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Cannot stat {source_path}: {exc}") from exc
        if size > _MAX_SPIRV_BYTES:
            raise ExtractError(f"SPIR-V module {source_path} is {size} bytes, past the {_MAX_SPIRV_BYTES}-byte cap")

        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read SPIR-V file {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"SPIR-V module {source_path} is too large to read") from exc

        endian, version, generator, bound, entries = self._parse(raw, source_path)

        version_str = f"{(version >> 16) & 0xFF}.{(version >> 8) & 0xFF}"

        yield GPUCodeBlob.from_bytes(
            raw,
            # SPIR-V is vendor-agnostic, but ``vendor`` has to carry some
            # value and Intel's oneAPI/SYCL is the dominant producer of
            # SPIR-V on the platforms this package covers.  Tag it "intel";
            # container_format="spirv" is the unambiguous signal for anyone
            # keying on format rather than vendor.
            vendor="intel",
            target_arch="spirv",
            container_format="spirv",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method="spirv",
            container_metadata={
                "spirv_endian": endian,
                "spirv_version": version_str,
                "spirv_generator": generator,
                "spirv_bound": bound,
                "entries": entries,
            },
        )

    @staticmethod
    def _parse(raw: bytes, source_path: Path) -> tuple[str, int, int, int, list[str]]:
        if len(raw) < HEADER_BYTES:
            raise ExtractError(f"SPIR-V file too small for header: {source_path}")

        if raw[:4] == b"\x03\x02\x23\x07":
            endian = "<"
            endian_name = "little"
        elif raw[:4] == b"\x07\x23\x02\x03":
            endian = ">"
            endian_name = "big"
        else:
            raise ExtractError(f"Not a SPIR-V file (bad magic): {source_path}")

        magic, version, generator, bound, schema = struct.unpack(f"{endian}5I", raw[:HEADER_BYTES])
        if magic not in (SPIRV_MAGIC_LE, SPIRV_MAGIC_BE):
            raise ExtractError(f"SPIR-V magic mismatch after endian detection: {source_path}")

        entries = list(_iter_entry_points(raw, endian))
        logger.debug(
            "SPIR-V {}: version={:08x} generator={:08x} bound={} entries={}",
            source_path.name,
            version,
            generator,
            bound,
            len(entries),
        )
        _ = schema  # reserved/unused today
        return endian_name, version, generator, bound, entries


def _iter_entry_points(raw: bytes, endian: str) -> Iterator[str]:
    """Walk the instruction stream yielding ``OpEntryPoint`` names."""
    pos = HEADER_BYTES
    total = len(raw)
    while pos + 4 <= total:
        (word0,) = struct.unpack_from(f"{endian}I", raw, pos)
        word_count = (word0 >> 16) & 0xFFFF
        opcode = word0 & 0xFFFF
        if word_count == 0:
            # Malformed; avoid infinite loop.
            return
        instr_bytes = word_count * 4
        if pos + instr_bytes > total:
            return

        if opcode == OP_ENTRY_POINT and word_count >= 4:
            # Layout: word0 | execution_model | entry_id | name (null-terminated,
            # padded to a word boundary) | interface ids...
            # We skip the execution model (word 1) and entry id (word 2), then
            # read the name starting at word 3.
            name_start = pos + 3 * 4
            literal = _literal_chars(raw, name_start, pos + instr_bytes, endian)
            # Scan for null terminator up to end of instruction.
            name_end = literal.find(b"\x00")
            if name_end != -1:
                try:
                    yield literal[:name_end].decode("utf-8")
                except UnicodeDecodeError:
                    # Non-UTF-8 name -- shouldn't happen per spec, but don't crash.
                    pass

        pos += instr_bytes


def _literal_chars(raw: bytes, start: int, end: int, endian: str) -> bytes:
    """Return ``raw[start:end]`` as characters in the order the module means.

    SPIR-V packs a string literal four characters to a word, the first
    character in the low-order byte, so the on-disk byte order within each
    word is the character order only in a little-endian module. A big-endian
    one has each word's bytes reversed on disk; reading the slice raw yielded
    ``k_ymenre`` for ``my_kernel``, which is silently wrong metadata rather
    than a visible failure. Both bounds are word-aligned, so the region
    divides evenly into words.
    """
    region = raw[start:end]
    if endian == "<":
        return region
    return b"".join(region[i : i + 4][::-1] for i in range(0, len(region), 4))
