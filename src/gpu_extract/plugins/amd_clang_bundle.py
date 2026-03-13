# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for clang/HIP offload bundle files.

A ``__CLANG_OFFLOAD_BUNDLE__`` is the layout clang emits when a single
translation unit targets multiple devices (host + one or more GPU
triples).  For AMD HIP compilation it's the default format for
``.co``, ``.hsaco``, and ``.bc`` bundles, and is also embedded in host
ELFs under ``.hip_fatbin`` / ``.hipFatBinSegment`` sections.

File layout (little-endian throughout)::

    0..24       magic "__CLANG_OFFLOAD_BUNDLE__"
    24..32      uint64 number of entries
    repeat for each entry:
        uint64  offset   -- position of the embedded payload in the bundle
        uint64  size     -- bytes of payload (0 for an empty host stub)
        uint64  triple_size
        triple   -- triple_size bytes of ASCII, e.g.
                   "hipv4-amdgcn-amd-amdhsa--gfx1100" or
                   "host-x86_64-unknown-linux--"

Triple grammar (loose)::

    {runtime}-{arch}-{vendor}-{os}--{processor}

Examples seen in the wild:

    hipv4-amdgcn-amd-amdhsa--gfx1100   -> AMD RDNA3 kernel
    hip-amdgcn-amd-amdhsa--gfx940      -> AMD CDNA3 kernel
    host-x86_64-unknown-linux--        -> host stub, size=0 (skip)
    sycl-spir64-unknown-unknown--      -> Intel SYCL (not handled here)
    openmp-nvptx64-nvidia-cuda--sm_70  -> NVIDIA OpenMP (not handled here)

We emit one :class:`GPUCodeBlob` per AMD entry.  Entries for other
targets are skipped rather than emitted with a guessed vendor; a
separate plugin can claim them without this one changing.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract._safe import Budget, DisjointRanges, unpack_at
from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

CLANG_OFFLOAD_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
HEADER_COUNT_OFFSET = len(CLANG_OFFLOAD_MAGIC)
HEADER_FIXED_SIZE = HEADER_COUNT_OFFSET + 8  # magic + uint64 count
ENTRY_FIXED_SIZE = 24  # offset + size + triple_size

# Runtime prefixes in the triple that indicate an AMD GPU code entry.
_AMD_ARCH_TOKENS = frozenset({"amdgcn", "r600"})


# Refuse rather than die. A bare read_bytes() on a huge sparse file raises
# MemoryError, which is not an ExtractError, so it escapes extract_blobs()
# and ends the caller's directory sweep on the first bad file. The hardened
# plugins here all cap before they read; these were the stragglers.
_MAX_BUNDLE_BYTES = 2147483648


class AmdClangBundleIngestPlugin:
    """Ingest plugin for ``__CLANG_OFFLOAD_BUNDLE__`` files."""

    name: str = "amd_clang_bundle"
    supported_extensions: set[str] = {".co", ".hsaco", ".bc", ".o", ""}
    supported_magic_bytes: list[bytes] = [CLANG_OFFLOAD_MAGIC]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` iff ``content_head`` starts with the bundle magic."""
        return content_head[: len(CLANG_OFFLOAD_MAGIC)] == CLANG_OFFLOAD_MAGIC

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Yield one :class:`GPUCodeBlob` per AMD GPU entry in the bundle."""
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Cannot stat {source_path}: {exc}") from exc
        if size > _MAX_BUNDLE_BYTES:
            raise ExtractError(
                f"clang offload bundle {source_path} is {size} bytes, past the {_MAX_BUNDLE_BYTES}-byte cap"
            )

        try:
            data = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read clang offload bundle {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"clang offload bundle {source_path} is too large to read") from exc

        yield from self._parse(data, source_path)

    def extract_from_bytes(
        self,
        data: bytes,
        *,
        source_path: Path,
        extraction_prefix: list[str],
        extraction_method: str | None = None,
    ) -> Iterator[GPUCodeBlob]:
        """Parse a bundle already held in memory.

        The PE and Mach-O host plugins find bundles embedded in a section and
        have the bytes in hand.  They used to hand them over by writing a
        temporary file next to the input and calling :meth:`extract` on it,
        which put the tool's own droppings in the directory being scanned;
        this is the same parse without the filesystem round trip.  Mirrors
        :meth:`gpu_extract.plugins.fatbin.FatbinIngestPlugin.extract_from_bytes`.
        """
        yield from self._parse(data, source_path, extraction_prefix, extraction_method)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _parse(
        self,
        data: bytes,
        source_path: Path,
        extraction_prefix: list[str] | None = None,
        extraction_method: str | None = None,
    ) -> Iterator[GPUCodeBlob]:
        if len(data) < HEADER_FIXED_SIZE:
            raise ExtractError(f"Clang offload bundle too small: {source_path}")
        if data[: len(CLANG_OFFLOAD_MAGIC)] != CLANG_OFFLOAD_MAGIC:
            raise ExtractError(f"Missing clang offload bundle magic: {source_path}")

        n_entries = unpack_at(data, HEADER_COUNT_OFFSET, "<Q", "clang bundle entry count")[0]
        # Each entry carries at least ENTRY_FIXED_SIZE bytes plus its triple.
        # Reject outlandishly large counts early so we don't OOM on garbage.
        max_plausible = len(data) // ENTRY_FIXED_SIZE
        if n_entries > max_plausible:
            raise ExtractError(
                f"Clang offload bundle claims {n_entries} entries but only "
                f"{len(data)} bytes are available: {source_path}"
            )

        prefix = [source_path.name] if extraction_prefix is None else list(extraction_prefix)

        # Each entry is bounds-checked on its own (offset + size <= len(data)),
        # but nothing checked the *sum*: every entry may legally declare the
        # whole file as its payload, so 8,191 entries in a 256 KiB bundle
        # emitted 2.0 GiB. Two payloads carved from one bundle describe
        # distinct regions of it, so overlap is malformed, and the running
        # total is budgeted against the input size besides.
        claimed = DisjointRanges()
        budget = Budget(len(data), what=f"clang offload bundle {source_path.name}")

        pos = HEADER_FIXED_SIZE
        for entry_idx in range(n_entries):
            entry = self._read_entry(data, pos, entry_idx, source_path)
            if entry is None:
                return
            offset, size, triple, next_pos = entry
            pos = next_pos

            vendor, arch = self._classify_triple(triple)
            if vendor != "amd":
                logger.debug(
                    "Skipping non-AMD clang bundle entry {} triple={!r}",
                    entry_idx,
                    triple,
                )
                continue
            if size == 0:
                logger.debug("Skipping empty AMD entry {} triple={!r}", entry_idx, triple)
                continue
            if offset + size > len(data):
                logger.warning(
                    "Entry {} payload out of bounds (offset={}, size={}, data_len={})",
                    entry_idx,
                    offset,
                    size,
                    len(data),
                )
                continue

            claimed.claim(offset, size, f"clang bundle entry {entry_idx} payload")
            budget.take(size)

            payload = data[offset : offset + size]
            yield GPUCodeBlob.from_bytes(
                payload,
                vendor="amd",
                target_arch=arch,
                container_format="amdgpu_co",
                source_artifact=source_path,
                extraction_path=[*prefix, f"clang_bundle[{entry_idx}]:{triple}"],
                extraction_method=extraction_method or self.name,
                container_metadata={
                    "clang_bundle_triple": triple,
                    "clang_bundle_entry_index": entry_idx,
                    "clang_bundle_offset": offset,
                    "clang_bundle_size": size,
                },
            )

    @staticmethod
    def _read_entry(data: bytes, pos: int, entry_idx: int, source_path: Path) -> tuple[int, int, str, int] | None:
        if pos + ENTRY_FIXED_SIZE > len(data):
            raise ExtractError(f"Clang offload bundle truncated at entry {entry_idx} header: {source_path}")
        offset, size, triple_size = unpack_at(data, pos, "<QQQ", f"clang bundle entry {entry_idx} header")
        pos += ENTRY_FIXED_SIZE
        if pos + triple_size > len(data):
            raise ExtractError(f"Clang offload bundle truncated at entry {entry_idx} triple: {source_path}")
        triple = data[pos : pos + triple_size].decode("ascii", errors="replace")
        pos += triple_size
        return offset, size, triple, pos

    @staticmethod
    def _classify_triple(triple: str) -> tuple[str, str]:
        """Map a bundle triple to (vendor, target_arch).

        Returns ``("unknown", "unknown")`` for anything we don't recognize.
        """
        parts = triple.split("-")
        # host entries start with "host"; we don't extract them.
        if parts and parts[0] == "host":
            return ("host", "")
        if len(parts) < 2:
            return ("unknown", "unknown")

        arch_token = parts[1]
        processor = triple.rsplit("--", 1)[-1] if "--" in triple else ""

        if arch_token in _AMD_ARCH_TOKENS:
            return ("amd", processor or "unknown")

        return ("unknown", processor or "unknown")
