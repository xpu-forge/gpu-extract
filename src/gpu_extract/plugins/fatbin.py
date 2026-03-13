# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for NVIDIA fatbin container files.

A fatbin bundles multiple GPU code objects (cubins and/or PTX) for
different SM targets into a single container.  The format starts with
a 16-byte header (magic ``0xBA55ED50``), followed by a sequence of
per-entry headers plus payloads.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract._safe import Budget, u16, u32, u64
from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Fatbin container constants
# ---------------------------------------------------------------------------

FATBIN_MAGIC = 0xBA55ED50

# Entry kinds
FATBIN_KIND_PTX = 1
FATBIN_KIND_ELF = 2  # cubin

ELF_MAGIC = b"\x7fELF"

# The smallest thing an ELF payload can be and still be one: a 32-bit ELF
# header.  The check this replaces was ``len(payload) >= 4 and payload[:4] !=
# ELF_MAGIC``, whose left half turned the validation *off* for anything shorter
# than four bytes -- so a zero-byte payload was waved straight through to
# ``GPUCodeBlob.from_bytes(b"")`` and came back with the sha256 of nothing.
MIN_ELF_PAYLOAD_BYTES = 52

# CUDA 12.x prepends a framing byte before the ELF magic; the prefix observed
# is one byte, and nothing legitimate needs more than a handful.
MAX_ELF_PREFIX_BYTES = 16

# A fatbin is not something to load into memory on the strength of a four-byte
# magic.  ``host_elf``, ``pe_host``, ``macho_host``, ``gsp`` and ``falcon``
# already refuse rather than die; this one used to read whatever it was given.
_MAX_FATBIN_BYTES = 2 * 1024 * 1024 * 1024


class FatbinIngestPlugin:
    """Ingest plugin for NVIDIA ``.fatbin`` container files."""

    name: str = "fatbin"
    supported_extensions: set[str] = {".fatbin"}
    supported_magic_bytes: list[bytes] = [b"\x50\xed\x55\xba"]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if *content_head* starts with the fatbin magic."""
        if len(content_head) < 4:
            return False
        return bool(u32(content_head, 0, "<", "fatbin magic") == FATBIN_MAGIC)

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Parse the fatbin container and yield one blob per embedded cubin.

        PTX entries are skipped (they are text, not machine code).
        """
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Failed to stat fatbin file {source_path}: {exc}") from exc
        if size > _MAX_FATBIN_BYTES:
            raise ExtractError(f"Fatbin {source_path} is {size} bytes, past the {_MAX_FATBIN_BYTES}-byte cap")

        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read fatbin file {source_path}: {exc}") from exc
        except MemoryError as exc:
            # A sparse file is small on disk and enormous in memory. Letting
            # MemoryError out ends the caller's whole directory sweep.
            raise ExtractError(f"Fatbin {source_path} does not fit in memory") from exc

        yield from self.extract_from_bytes(
            raw,
            source_path=source_path,
            extraction_prefix=[source_path.name],
        )

    def extract_from_bytes(
        self,
        data: bytes,
        *,
        source_path: Path,
        extraction_prefix: list[str],
        extraction_method: str | None = None,
    ) -> Iterator[GPUCodeBlob]:
        """Parse fatbin data from a byte buffer and yield GPU code blobs.

        This is also called by :class:`HostElfIngestPlugin` when it finds
        embedded fatbin data inside a host ELF section.

        Wired to :class:`~gpu_extract._safe.Budget`, which is what the rest of
        the package already used and this parser did not: a 480 KiB file of
        repeated 24-byte zero-payload entries yielded 20,000 blobs, every one
        of them zero bytes with the sha256 of the empty string for a
        ``blob_id``, and nothing anywhere counted them.
        """
        if len(data) < 16:
            logger.warning("Fatbin data too short ({} bytes)", len(data))
            return

        magic = u32(data, 0, "<", "fatbin magic")
        version = u16(data, 4, "<", "fatbin version")
        header_size = u16(data, 6, "<", "fatbin header size")
        if magic != FATBIN_MAGIC:
            logger.warning(
                "Fatbin magic mismatch: expected 0x{:08X}, got 0x{:08X}",
                FATBIN_MAGIC,
                magic,
            )
            return

        total_size = u64(data, 8, "<", "fatbin total size")

        logger.debug(
            "Fatbin header: version={}, header_size={}, total_size={}",
            version,
            header_size,
            total_size,
        )

        # A fatbin's entries are laid out nose to tail -- the walk advances by
        # header + payload -- so no two payloads can name the same bytes, and
        # a region ledger would never fire here.  What a crafted fatbin *can*
        # do is describe one entry per few dozen bytes, so the bounds that
        # bite are the entry count and the blob count.
        budget = Budget(len(data), what=f"fatbin {source_path.name}")

        # Walk entries after the container header
        pos = header_size
        entry_index = 0

        while pos < len(data) and pos < header_size + total_size:
            # Counted whether or not the entry is worth anything: a container
            # that names tens of thousands of entries it will skip is not a
            # real artifact, and the walk should not be free.
            budget.step()

            # Work out the stride BEFORE deciding what to do with the entry. A
            # header_size of zero means the stride is zero, and a zero stride is
            # an infinite loop: a 40-byte file that parses as one valid entry
            # will emit that entry forever. The guard used to live only on the
            # failure path, which is exactly the path such a file does not take.
            entry_header_size, payload_size = self._entry_sizes(data, pos)
            if entry_header_size == 0:
                logger.debug("Cannot determine entry size at offset {}, stopping", pos)
                break

            blob = self._parse_entry(
                data,
                pos,
                entry_index,
                source_path=source_path,
                extraction_prefix=extraction_prefix,
                extraction_method=extraction_method,
            )
            if blob is not None:
                budget.take(len(blob.raw_bytes))
                entry_index += 1
                yield blob

            next_pos = pos + entry_header_size + payload_size
            if next_pos <= pos:
                # Belt and braces: nothing below should be able to produce this,
                # but the cost of being wrong here is a hang rather than a bad
                # decode, so refuse to not make progress.
                logger.debug("Entry at offset {} does not advance, stopping", pos)
                break
            pos = next_pos

    def _entry_sizes(self, data: bytes, pos: int) -> tuple[int, int]:
        """Return (entry_header_size, payload_size) for the entry at *pos*.

        Returns (0, 0) if the entry cannot be parsed.
        """
        if pos + 24 > len(data):
            return (0, 0)

        # Entry header layout:
        #   offset 0:  u16 kind
        #   offset 2:  u16 unknown1
        #   offset 4:  u32 header_size
        #   offset 8:  u64 payload_size
        #   offset 16: u32 unknown2
        #   offset 20: u32 sm_version
        #   ... (rest of header up to header_size)
        entry_header_size = u32(data, pos + 4, "<", "fatbin entry header size")
        payload_size = u64(data, pos + 8, "<", "fatbin entry payload size")

        if entry_header_size == 0:
            return (0, 0)

        return (entry_header_size, payload_size)

    def _parse_entry(
        self,
        data: bytes,
        pos: int,
        entry_index: int,
        *,
        source_path: Path,
        extraction_prefix: list[str],
        extraction_method: str | None = None,
    ) -> GPUCodeBlob | None:
        """Parse a single fatbin entry.  Returns ``None`` for PTX or invalid."""
        if pos + 24 > len(data):
            return None

        kind = u16(data, pos, "<", f"fatbin entry {entry_index} kind")
        entry_header_size = u32(data, pos + 4, "<", f"fatbin entry {entry_index} header size")
        payload_size = u64(data, pos + 8, "<", f"fatbin entry {entry_index} payload size")

        # SM field moved between CUDA major versions. Two layouts seen
        # in the wild:
        #   * CUDA 11.x: entry_header_size == 48; sm_version at +20.
        #   * CUDA 12.x: entry_header_size == 64; sm_version at +28
        #     (offset +20 holds the high half of compressed_size and
        #     reads as 0, which silently mislabels every CUDA 12.x
        #     cubin as "sm_0").
        sm_version = 0
        if entry_header_size >= 32 and pos + entry_header_size <= len(data):
            sm_field_off = 28 if entry_header_size >= 64 else 20
            sm_version = u32(data, pos + sm_field_off, "<", f"fatbin entry {entry_index} sm version")

        logger.debug(
            "Fatbin entry {}: kind={}, header_size={}, payload_size={}, sm={}",
            entry_index,
            kind,
            entry_header_size,
            payload_size,
            sm_version,
        )

        if kind == FATBIN_KIND_PTX:
            logger.debug("Skipping PTX entry {}", entry_index)
            return None

        if kind != FATBIN_KIND_ELF:
            logger.debug("Skipping unknown fatbin entry kind {} at offset {}", kind, pos)
            return None

        # An ELF entry that declares no payload has nothing in it. The check
        # below used to read ``len(payload) >= 4 and payload[:4] != ELF_MAGIC``,
        # so a payload too short to hold the magic skipped validation entirely
        # and was emitted as a blob of nothing.
        if payload_size < MIN_ELF_PAYLOAD_BYTES:
            logger.warning(
                "Fatbin entry {} declares a {}-byte ELF payload, too small to be one; skipping",
                entry_index,
                payload_size,
            )
            return None

        # Extract the cubin payload
        payload_start = pos + entry_header_size
        payload_end = payload_start + payload_size
        if payload_end > len(data):
            logger.warning(
                "Fatbin entry {} payload exceeds data bounds (start={}, size={}, data_len={})",
                entry_index,
                payload_start,
                payload_size,
                len(data),
            )
            return None

        payload = data[payload_start:payload_end]

        # Validate it looks like an ELF.  CUDA 12.x prepends a single
        # ``0xa2`` framing byte before the ELF magic in every entry
        # (regardless of whether the entry is compressed); skip up to a
        # small leading prefix when locating the ELF header.
        if payload[:4] != ELF_MAGIC:
            elf_start = payload[:MAX_ELF_PREFIX_BYTES].find(ELF_MAGIC)
            if elf_start > 0:
                logger.debug(
                    "Fatbin entry {} payload prefixed by {} byte(s) before ELF magic; skipping prefix",
                    entry_index,
                    elf_start,
                )
                payload = payload[elf_start:]
            else:
                logger.warning(
                    "Fatbin entry {} ELF payload does not start with ELF magic (first 8 bytes: {})",
                    entry_index,
                    payload[:8].hex(),
                )
                return None

        target_arch = f"sm_{sm_version}" if sm_version else "unknown"
        extraction_path = extraction_prefix + [f"entry_{entry_index}_{target_arch}"]

        return GPUCodeBlob.from_bytes(
            payload,
            vendor="nvidia",
            target_arch=target_arch,
            container_format="fatbin_extracted",
            source_artifact=source_path,
            extraction_path=extraction_path,
            # A host plugin that dug this fatbin out of an ELF/PE/Mach-O owns the
            # resulting blob; the field is documented as "which plugin produced
            # this", and three provenances collapsing to "fatbin" made that false.
            extraction_method=extraction_method or self.name,
            container_metadata={
                "fatbin_entry_index": entry_index,
                "fatbin_kind": kind,
                "fatbin_sm_version": sm_version,
                "fatbin_entry_header_size": entry_header_size,
                "fatbin_payload_size": int(payload_size),
            },
        )
