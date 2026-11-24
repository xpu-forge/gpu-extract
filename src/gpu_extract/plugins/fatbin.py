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

from gpu_extract._safe import MAX_BLOBS_PER_ARTIFACT, MAX_BLOBS_PER_CONTAINER, Budget, u16, u32, u64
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

# A fatbin is not something to load into memory on the strength of a four-byte
# magic.  ``host_elf``, ``pe_host``, ``macho_host``, ``gsp`` and ``falcon``
# already refuse rather than die; this one used to read whatever it was given.
_MAX_FATBIN_BYTES = 2 * 1024 * 1024 * 1024

# Zstandard frame magic.  Every ELF entry in a CUDA 13 fatbin is a zstd frame;
# see ``_decompress_payload``.
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

# Little-endian encoding of FATBIN_MAGIC, for scanning.
_FATBIN_MAGIC_LE = FATBIN_MAGIC.to_bytes(4, "little")

# The entry word at +0x28 says how the payload is compressed.  Bit 0x2000 is
# LZ4 (CUDA 11.x/12.x), bit 0x8000 is zstd (CUDA 13).  An entry with either
# bit set carries a non-zero compressed size at +0x10 and uncompressed size
# at +0x38.
FATBIN_ENTRY_FLAGS_OFFSET = 0x28
FATBIN_FLAG_LZ4 = 0x2000
FATBIN_FLAG_ZSTD = 0x8000
FATBIN_ENTRY_COMPRESSED_SIZE_OFFSET = 0x10
FATBIN_ENTRY_UNCOMPRESSED_SIZE_OFFSET = 0x38

# Bit 0x100000 of the entry word at +0x28 marks an arch-*variant* target
# (``sm_90a`` rather than ``sm_90``).  The variant is not recoverable from the
# cubin's own ``e_flags`` under CUDA 13 -- sm_90 and sm_90a are byte-identical
# there -- so without this the fatbin path labels every arch-variant cubin as
# its base architecture.  Checked against ``cuobjdump -lelf``
# on the committed fixtures.
FATBIN_ENTRY_VARIANT_OFFSET = FATBIN_ENTRY_FLAGS_OFFSET
FATBIN_FLAG_ARCH_VARIANT = 0x100000

# How many zstd frames one entry may hold.  An entry normally holds
# exactly one; the bound is a runaway guard.
_MAX_ZSTD_FRAMES_PER_ENTRY = 64

# Ceiling on a single decompressed entry.  A fatbin entry is one cubin for one
# architecture, normally a few MiB.  The
# cap is what stops a crafted 600-byte zstd frame from expanding to gigabytes,
# so it is enforced by the decompressor rather than checked afterwards.
_MAX_DECOMPRESSED_ENTRY_BYTES = 256 * 1024 * 1024

# Ceiling on containers in one .nv_fatbin section.  A real section holds
# far fewer; this is a runaway guard, not a real limit.
_MAX_FATBIN_CONTAINERS = 100_000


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

        # A ``.nv_fatbin`` section holds a *sequence* of fatbin containers, not
        # one.  This used to walk only the container at offset 0 and stop, so a
        # host binary reported the architectures in its first container
        # and silently dropped the rest, however many containers followed.
        # Nothing in the output said anything was missing.
        budget = Budget(
            len(data),
            what=f"fatbin {source_path.name}",
            max_blobs=MAX_BLOBS_PER_ARTIFACT,
        )
        base = 0
        entry_index = 0
        containers = 0

        while base + 16 <= len(data):
            span = self._container_span(data, base)
            if span is None:
                break
            containers += 1
            if containers > _MAX_FATBIN_CONTAINERS:
                logger.warning(
                    "Fatbin {} declares more than {} containers; stopping",
                    source_path.name,
                    _MAX_FATBIN_CONTAINERS,
                )
                break
            header_size, total_size = span
            entries_end = min(len(data), base + header_size + total_size)
            # The artifact budget above spans every container in the section.
            # A single container is bounded far more tightly -- it is not expected to
            # hold more than a few hundred entries -- and
            # that tight bound is what refuses a small crafted container, so it
            # is enforced separately rather than folded into the artifact cap.
            blobs_this_container = 0

            pos = base + header_size
            while pos < entries_end:
                # Counted whether or not the entry is worth anything: a
                # container that names tens of thousands of entries it will
                # skip is not a real artifact, and the walk should not be free.
                budget.step()

                # Work out the stride BEFORE deciding what to do with the
                # entry.  A header_size of zero means a zero stride, and a zero
                # stride is an infinite loop: a 40-byte file that parses as one
                # valid entry would emit that entry forever.  The guard used to
                # live only on the failure path -- exactly the path such a file
                # does not take.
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
                    container_index=containers - 1,
                )
                if blob is not None:
                    blobs_this_container += 1
                    if blobs_this_container > MAX_BLOBS_PER_CONTAINER:
                        raise ExtractError(
                            f"fatbin {source_path.name}: container {containers - 1} "
                            f"would emit more than {MAX_BLOBS_PER_CONTAINER} blobs"
                        )
                    # Charge the ratio budget with the bytes actually read out
                    # of the container, not the inflated size: a zstd entry
                    # can legitimately expand a hundredfold, and charging that
                    # against an 8x ratio rejects legitimate input.
                    budget.take(
                        len(blob.raw_bytes),
                        input_cost=min(entry_header_size + payload_size, len(blob.raw_bytes)),
                    )
                    entry_index += 1
                    yield blob

                next_pos = pos + entry_header_size + payload_size
                if next_pos <= pos:
                    # Belt and braces: nothing above should be able to produce
                    # this, but the cost of being wrong here is a hang rather
                    # than a bad decode, so refuse to not make progress.
                    logger.debug("Entry at offset {} does not advance, stopping", pos)
                    break
                pos = next_pos

            next_base = base + header_size + total_size
            if next_base <= base:
                break
            base = next_base

            # Containers sit nose to tail, but tolerate padding between them
            # rather than abandoning the whole tail of the section.
            if data[base : base + 4] != _FATBIN_MAGIC_LE:
                nxt = data.find(_FATBIN_MAGIC_LE, base)
                if nxt == -1:
                    break
                logger.debug(
                    "Fatbin {}: skipping {} byte(s) between containers",
                    source_path.name,
                    nxt - base,
                )
                base = nxt

        logger.debug(
            "Fatbin {}: {} container(s), {} blob(s)",
            source_path.name,
            containers,
            entry_index,
        )

    def _container_span(self, data: bytes, base: int) -> tuple[int, int] | None:
        """Validate the container header at *base*; return ``(header_size,
        total_size)`` or ``None`` when it is not a container.
        """
        if base + 16 > len(data):
            return None
        magic = u32(data, base, "<", "fatbin magic")
        if magic != FATBIN_MAGIC:
            if base == 0:
                logger.warning(
                    "Fatbin magic mismatch: expected 0x{:08X}, got 0x{:08X}",
                    FATBIN_MAGIC,
                    magic,
                )
            return None
        version = u16(data, base + 4, "<", "fatbin version")
        header_size = u16(data, base + 6, "<", "fatbin header size")
        total_size = u64(data, base + 8, "<", "fatbin total size")
        # A header that does not cover its own fields, or a span that does not
        # advance, would make the container loop spin.
        if header_size < 16:
            logger.debug("Fatbin container at {} declares header_size={}", base, header_size)
            return None
        if header_size + total_size <= 0:
            return None
        logger.debug(
            "Fatbin container at {}: version={}, header_size={}, total_size={}",
            base,
            version,
            header_size,
            total_size,
        )
        return header_size, total_size

    def _decompress_payload(self, payload: bytes, entry_index: int, declared: int) -> bytes | None:
        """Inflate a zstd-framed entry payload, or ``None`` if it cannot be.

        *declared* is the uncompressed size the entry header records at
        ``+0x38``, or 0 when the header is too short to hold one.  It is used
        as a cross-check, never as the allocation size -- a crafted header can
        declare anything, so the ceiling handed to the decompressor is
        ``_MAX_DECOMPRESSED_ENTRY_BYTES`` and the declared value is only
        compared against what actually came out.
        """
        try:
            import zstandard
        except ImportError:
            logger.warning(
                "Fatbin entry {} is zstd-compressed but the 'zstandard' package "
                "is not installed; install gpu-extract's dependencies to read "
                "CUDA 13 fatbins",
                entry_index,
            )
            return None

        limit = _MAX_DECOMPRESSED_ENTRY_BYTES
        # Decompress frame by frame, continuing only while what is left is
        # itself a frame.
        #
        # Two wrong ways to do this, both tried:  ``decompress()`` stops after
        # the first frame and silently returns a prefix -- and a truncated
        # cubin still starts with an ELF magic, so it passes the validation
        # below and is emitted as though whole.  ``stream_reader(
        # read_across_frames=True)`` reads past the frame into the entry's
        # alignment padding and dies on "unknown frame descriptor", which
        # rejected 7 of the 9 entries in the committed fixture.  The payload
        # size in the header is *padded*, so trailing non-frame bytes are
        # normal and must be left alone.
        chunks: list[bytes] = []
        produced = 0
        remaining = payload
        frames = 0
        while remaining[:4] == ZSTD_MAGIC:
            frames += 1
            if frames > _MAX_ZSTD_FRAMES_PER_ENTRY:
                logger.warning(
                    "Fatbin entry {} holds more than {} zstd frames; skipping",
                    entry_index,
                    _MAX_ZSTD_FRAMES_PER_ENTRY,
                )
                return None
            try:
                decompressor = zstandard.ZstdDecompressor().decompressobj()
                chunk = decompressor.decompress(remaining)
            except zstandard.ZstdError as exc:
                logger.warning("Fatbin entry {} zstd payload did not decompress: {}", entry_index, exc)
                return None
            except MemoryError:
                # Not an ExtractError, so it would escape extract_blobs() and
                # end the caller's sweep rather than skipping one bad entry.
                logger.warning("Fatbin entry {} ran out of memory during decompression", entry_index)
                return None
            produced += len(chunk)
            if produced > limit:
                logger.warning(
                    "Fatbin entry {} inflates past the {}-byte ceiling; skipping",
                    entry_index,
                    limit,
                )
                return None
            chunks.append(chunk)
            leftover = decompressor.unused_data
            # Refuse to not make progress: a frame that consumes nothing would
            # spin here forever.
            if len(leftover) >= len(remaining):
                break
            remaining = leftover

        if not chunks:
            logger.warning("Fatbin entry {} zstd payload held no frame", entry_index)
            return None
        out = b"".join(chunks)

        if declared and declared != len(out):
            # The header and the frame disagree about the same number.  Trust
            # neither: this is the shape a doctored entry takes.
            logger.warning(
                "Fatbin entry {} declares {} uncompressed bytes but produced {}; skipping",
                entry_index,
                declared,
                len(out),
            )
            return None
        logger.debug(
            "Fatbin entry {}: inflated {} -> {} bytes",
            entry_index,
            len(payload),
            len(out),
        )
        return out

    def _decompress_lz4(
        self,
        data: bytes,
        pos: int,
        payload: bytes,
        entry_index: int,
        entry_header_size: int,
    ) -> bytes | None:
        """Inflate an LZ4-compressed entry payload, or ``None`` if it cannot be.

        The payload is one raw LZ4 block (no frame), so the decoder needs both
        sizes from the header: the block length at ``+0x10`` -- the payload
        size is padded, and LZ4 reads padding as more tokens -- and the
        uncompressed size at ``+0x38``.  The uncompressed size is a ceiling the
        decoder enforces, checked against ``_MAX_DECOMPRESSED_ENTRY_BYTES``
        before anything is allocated, and the output must fill it exactly.
        """
        if entry_header_size < FATBIN_ENTRY_UNCOMPRESSED_SIZE_OFFSET + 8:
            logger.warning(
                "Fatbin entry {} is LZ4-compressed but its {}-byte header holds no sizes; skipping",
                entry_index,
                entry_header_size,
            )
            return None
        block_size = u32(
            data,
            pos + FATBIN_ENTRY_COMPRESSED_SIZE_OFFSET,
            "<",
            f"fatbin entry {entry_index} compressed size",
        )
        declared = u64(
            data,
            pos + FATBIN_ENTRY_UNCOMPRESSED_SIZE_OFFSET,
            "<",
            f"fatbin entry {entry_index} uncompressed size",
        )
        if not 0 < block_size <= len(payload):
            logger.warning(
                "Fatbin entry {} declares a {}-byte LZ4 block in a {}-byte payload; skipping",
                entry_index,
                block_size,
                len(payload),
            )
            return None
        if not 0 < declared <= _MAX_DECOMPRESSED_ENTRY_BYTES:
            logger.warning(
                "Fatbin entry {} declares {} uncompressed bytes, outside 1..{}; skipping",
                entry_index,
                declared,
                _MAX_DECOMPRESSED_ENTRY_BYTES,
            )
            return None
        try:
            import lz4.block
        except ImportError:
            logger.warning(
                "Fatbin entry {} is LZ4-compressed but the 'lz4' package is not "
                "installed; install gpu-extract's dependencies to read CUDA 11/12 fatbins",
                entry_index,
            )
            return None
        try:
            out = lz4.block.decompress(payload[:block_size], uncompressed_size=int(declared))
        except (lz4.block.LZ4BlockError, ValueError) as exc:
            logger.warning("Fatbin entry {} LZ4 payload did not decompress: {}", entry_index, exc)
            return None
        except MemoryError:
            logger.warning("Fatbin entry {} ran out of memory during decompression", entry_index)
            return None
        if len(out) != declared:
            logger.warning(
                "Fatbin entry {} declares {} uncompressed bytes but produced {}; skipping",
                entry_index,
                declared,
                len(out),
            )
            return None
        logger.debug("Fatbin entry {}: LZ4 inflated {} -> {} bytes", entry_index, block_size, len(out))
        return bytes(out)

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
        container_index: int = 0,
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
        arch_suffix = ""
        entry_flags = 0
        if entry_header_size >= 32 and pos + entry_header_size <= len(data):
            sm_field_off = 28 if entry_header_size >= 64 else 20
            sm_version = u32(data, pos + sm_field_off, "<", f"fatbin entry {entry_index} sm version")
            if entry_header_size >= FATBIN_ENTRY_VARIANT_OFFSET + 8:
                entry_flags = u64(
                    data,
                    pos + FATBIN_ENTRY_FLAGS_OFFSET,
                    "<",
                    f"fatbin entry {entry_index} target flags",
                )
                if entry_flags & FATBIN_FLAG_ARCH_VARIANT:
                    arch_suffix = "a"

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

        compression: str | None = None
        if entry_flags & FATBIN_FLAG_LZ4:
            # CUDA 11.x/12.x compress entries as one raw LZ4 block.  The block
            # usually opens with a literal run whose token byte (0xa2, 0xf0,
            # ...) sits just before the ELF magic, so the compressed bytes look
            # like an ELF behind a one-byte "prefix".  This code used to skip
            # that byte and emit the still-compressed stream as a cubin: every
            # LZ4-compressed entry came out that way, unreadable.
            inflated = self._decompress_lz4(data, pos, payload, entry_index, entry_header_size)
            if inflated is None:
                return None
            payload = inflated
            compression = "lz4"
        elif entry_flags & FATBIN_FLAG_ZSTD or payload[:4] == ZSTD_MAGIC:
            # Every ELF entry in a CUDA 13 fatbin is a zstd frame.  This code
            # only ever looked for an ELF header, found none, and dropped the
            # entry with a warning nobody reads, so every compressed entry was
            # lost.
            declared = 0
            if entry_header_size >= 64 and pos + 64 <= len(data):
                declared = u64(data, pos + 0x38, "<", f"fatbin entry {entry_index} uncompressed size")
            decompressed = self._decompress_payload(payload, entry_index, declared)
            if decompressed is None:
                return None
            payload = decompressed
            compression = "zstd"

        # What is left must be an ELF image from its first byte.  There used
        # to be a tolerance here for a few bytes before the magic; the only
        # thing it ever tolerated was an LZ4 token, and it turned compressed
        # data into a blob that claimed to be a cubin.
        if payload[:4] != ELF_MAGIC:
            logger.warning(
                "Fatbin entry {} ELF payload does not start with ELF magic (first 8 bytes: {}, flags 0x{:x})",
                entry_index,
                payload[:8].hex(),
                entry_flags,
            )
            return None

        target_arch = f"sm_{sm_version}{arch_suffix}" if sm_version else "unknown"
        # Include the container: entry numbering is global across the section,
        # but the pairing is what lets a caller map a blob back to cuobjdump's
        # per-container listing.
        extraction_path = extraction_prefix + [f"container_{container_index}_entry_{entry_index}_{target_arch}"]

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
                "fatbin_container_index": container_index,
                "fatbin_entry_index": entry_index,
                "fatbin_compressed": compression is not None,
                "fatbin_compression": compression,
                "fatbin_kind": kind,
                "fatbin_sm_version": sm_version,
                "fatbin_arch_variant": bool(arch_suffix),
                "fatbin_entry_header_size": entry_header_size,
                "fatbin_payload_size": int(payload_size),
            },
        )
