# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for host ELF binaries containing embedded GPU code.

Host executables embed device code in named sections, and the name says
which toolchain put it there:

* ``.nv_fatbin`` / ``.nv.fatbin`` / ``__nv_relfatbin`` /
  ``.nvFatBinSegment`` -- nvcc, CUDA runtime and ``-rdc=true`` flavours
* ``__nvptx_device_offload*`` -- clang/gcc OpenMP target offload to NVPTX
* ``.hip_fatbin`` / ``.hipFatBinSegment`` / ``__hip_fatbin`` -- ROCm HIP
* ``.omp_offloading*`` / ``.sycl_offload*`` / ``__sycl_offload_entries`` /
  ``__intel_offload`` / ``.intel.gpu`` -- oneAPI / icpx

This plugin used to know only the six NVIDIA names, while its PE and
Mach-O siblings already matched all four vendors -- so the package's
multi-vendor claim was false on Linux, which is the platform HIP actually
ships on. The section table and the payload dispatch below now mirror
:mod:`gpu_extract.plugins.pe_host`: recognise the section by name, then
identify the payload by its own magic and hand it to the parser that
owns that format (:class:`FatbinIngestPlugin` for a fatbin,
:class:`AmdClangBundleIngestPlugin` for a ``__CLANG_OFFLOAD_BUNDLE__``,
which is what a ROCm ``.hip_fatbin`` contains).
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract import _elf
from gpu_extract._safe import Budget, u16
from gpu_extract._sections import elf_names
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_clang_bundle import CLANG_OFFLOAD_MAGIC, AmdClangBundleIngestPlugin
from gpu_extract.plugins.fatbin import FATBIN_MAGIC, FatbinIngestPlugin
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EM_CUDA = 190

ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2


# Section names known to contain embedded GPU code, matched as prefixes so a
# split payload (``.nv_fatbin.1``) is still recognised.  Deliberately in step
# with ``_GPU_SECTION_PREFIXES`` in :mod:`gpu_extract.plugins.pe_host` and
# :mod:`gpu_extract.plugins.macho_host`: the three host formats carry the same
# device code, and a name one of them knows and the others do not is exactly
# the defect this list was widened to fix.  Three copies of one table is one
# copy too many -- it wants to live in a module all three host plugins import,
# and none of the three is that module.
#: Derived from the one shared table so the three host plugins cannot drift
#: apart again -- this list was NVIDIA-only while its PE and Mach-O siblings
#: already handled HIP, oneAPI and OpenMP.
GPU_SECTION_PREFIXES: tuple[str, ...] = tuple(sorted(elf_names()))

# Retained under its old name for callers that imported the section list.
GPU_SECTION_NAMES = frozenset(GPU_SECTION_PREFIXES)


def _is_gpu_section(name: str) -> bool:
    """Return whether *name* is a section that may carry device code."""
    return any(name.startswith(prefix) for prefix in GPU_SECTION_PREFIXES)


# Refuse rather than die. A host ELF this large is not something to load into
# memory on the strength of a four-byte magic.
_MAX_HOST_ELF_BYTES = 2 * 1024 * 1024 * 1024

_PLUGIN_NAME = "host_elf"


def _restamp(blob: GPUCodeBlob, delegate: str) -> GPUCodeBlob:
    """Name this plugin as the blob's producer, and the delegate as a variant.

    ``extraction_method`` is documented as "plugin that produced this", and a
    caller reads it to know which plugin to point at the file again.  The
    nested parsers stamp their own names, so a blob lifted out of a host ELF
    came back claiming ``"fatbin"`` -- a plugin that does not detect the host
    binary it was named against.  Which parser did the inner work is still
    worth knowing, so it moves to ``container_metadata`` with the rest of the
    provenance.
    """
    blob.extraction_method = _PLUGIN_NAME
    blob.container_metadata = dict(blob.container_metadata)
    blob.container_metadata["extraction_variant"] = delegate
    return blob


class HostElfIngestPlugin:
    """Ingest plugin for host ELF binaries with embedded GPU code.

    NVIDIA, AMD and Intel device code all reach a Linux host binary the same
    way -- a named section holding a container -- so all three are recognised
    here, exactly as the PE and Mach-O plugins already recognised them.
    """

    name: str = _PLUGIN_NAME
    supported_extensions: set[str] = {".elf", ".out", ".bin", ""}
    supported_magic_bytes: list[bytes] = [b"\x7fELF"]

    def __init__(self) -> None:
        # Reuse the existing parsers rather than duplicating them.
        self._fatbin_plugin = FatbinIngestPlugin()
        self._clang_bundle_plugin = AmdClangBundleIngestPlugin()

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if the file is a host (non-CUDA) ELF with GPU sections.

        The envelope check runs against ``content_head``; the section lookup
        that follows seeks rather than reading the file in, and shares its
        implementation with :meth:`extract`, so the two cannot disagree about
        whether a file carries GPU code.
        """
        if len(content_head) < 20:
            return False

        # Must be ELF
        if content_head[:4] != b"\x7fELF":
            return False

        # Determine endianness
        ei_data = content_head[5]
        endian = "<" if ei_data == ELFDATA2LSB else ">"

        # Must NOT be a CUDA ELF (that's handled by CubinIngestPlugin)
        try:
            e_machine = u16(content_head, 18, endian, "host ELF e_machine")
        except ExtractError:
            return False
        if e_machine == EM_CUDA:
            return False

        return bool(self._gpu_sections(source_path))

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Find embedded fatbin data in GPU sections and yield blobs."""
        gpu_sections = self._gpu_sections(source_path)
        if not gpu_sections:
            logger.info("No GPU sections found in {}", source_path)
            return

        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read host ELF {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"Host ELF {source_path} does not fit in memory") from exc

        budget = Budget(len(raw), what=f"host ELF {source_path.name}")

        for sec_name, sec_offset, sec_size in gpu_sections:
            logger.debug(
                "Processing GPU section '{}' at offset {} (size {})",
                sec_name,
                sec_offset,
                sec_size,
            )
            sec_data = raw[sec_offset : sec_offset + sec_size]

            # The section may contain one or more fatbin containers
            for blob in self._dispatch_section_payload(
                sec_data,
                source_path=source_path,
                section_name=sec_name,
            ):
                budget.take(len(blob.raw_bytes))
                yield blob

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _gpu_sections(self, path: Path) -> list[tuple[str, int, int]]:
        """Return ``[(name, offset, size), ...]`` for this ELF's GPU sections.

        The single source of truth for both :meth:`detect` and
        :meth:`extract`.  It used to be two code paths: ``detect`` swallowed
        every exception and answered "no GPU code here", while ``extract``
        ran the same parse unguarded and let ``struct.error`` escape -- so a
        file could be waved through detection and then blow up, or, worse,
        a genuine GPU binary could be silently skipped because an internal
        error looked like a negative match.
        """
        try:
            size = path.stat().st_size
        except OSError as exc:
            logger.warning("host_elf: cannot stat {}: {}", path, exc)
            return []
        if size > _MAX_HOST_ELF_BYTES:
            logger.warning(
                "host_elf: {} is {} bytes, past the {}-byte cap; not scanning it",
                path,
                size,
                _MAX_HOST_ELF_BYTES,
            )
            return []

        try:
            with path.open("rb") as fh:
                _hdr, sections = _elf.read_sections_from_file(fh, size)
        except ExtractError as exc:
            # A malformed section table is an internal failure, not a
            # negative match; say so rather than reporting "no GPU code".
            logger.warning("host_elf: {} has an unreadable section table: {}", path, exc)
            return []
        except OSError as exc:
            logger.warning("host_elf: read failed for {}: {}", path, exc)
            return []

        return [
            (sec["name"], sec["sh_offset"], sec["sh_size"])
            for sec in sections
            if _is_gpu_section(sec["name"]) and sec["sh_size"] > 0
        ]

    def _dispatch_section_payload(
        self,
        sec_data: bytes,
        *,
        source_path: Path,
        section_name: str,
    ) -> Iterator[GPUCodeBlob]:
        """Hand a GPU section's payload to the parser that owns its format.

        A section name says which toolchain wrote the section; the payload's
        own magic says what is in it.  An nvcc section holds a fatbin, a ROCm
        ``.hip_fatbin`` holds a ``__CLANG_OFFLOAD_BUNDLE__``, and either may
        turn up under an ``.omp_offloading`` name depending on the offload
        model, so both are looked for rather than inferred from the name.
        """
        for blob in self._extract_fatbins_from_section(
            sec_data,
            source_path=source_path,
            section_name=section_name,
        ):
            yield _restamp(blob, "fatbin")

        bundle_off = sec_data.find(CLANG_OFFLOAD_MAGIC)
        if bundle_off != -1:
            for blob in self._clang_bundle_plugin.extract_from_bytes(
                sec_data[bundle_off:],
                source_path=source_path,
                extraction_prefix=[source_path.name, section_name],
            ):
                yield _restamp(blob, "amd_clang_bundle")

    def _extract_fatbins_from_section(
        self,
        sec_data: bytes,
        *,
        source_path: Path,
        section_name: str,
    ) -> Iterator[GPUCodeBlob]:
        """Scan section data for fatbin containers and extract blobs.

        A single section may contain one contiguous fatbin, or the fatbin
        magic may appear at an offset (e.g. after a fatbin wrapper struct).
        We scan for all occurrences of the fatbin magic.
        """
        pos = 0
        fatbin_index = 0

        while pos + 4 <= len(sec_data):
            # Scan for fatbin magic
            magic_pos = self._find_fatbin_magic(sec_data, pos)
            if magic_pos < 0:
                break

            logger.debug(
                "Found fatbin magic in section '{}' at offset {}",
                section_name,
                magic_pos,
            )

            # Try to determine fatbin size from the header
            if magic_pos + 16 <= len(sec_data):
                fatbin_total = struct.unpack_from("<Q", sec_data, magic_pos + 8)[0]
                fatbin_header_size = struct.unpack_from("<H", sec_data, magic_pos + 6)[0]
                fatbin_end = magic_pos + fatbin_header_size + fatbin_total

                # Clamp to section bounds
                if fatbin_end > len(sec_data):
                    fatbin_end = len(sec_data)

                fatbin_data = sec_data[magic_pos:fatbin_end]
            else:
                fatbin_data = sec_data[magic_pos:]

            extraction_prefix = [
                source_path.name,
                f"{section_name}[{fatbin_index}]",
            ]

            yield from self._fatbin_plugin.extract_from_bytes(
                fatbin_data,
                source_path=source_path,
                extraction_prefix=extraction_prefix,
            )

            # Advance past this fatbin
            if magic_pos + 16 <= len(sec_data):
                pos = magic_pos + max(fatbin_header_size + fatbin_total, 4)
            else:
                pos = magic_pos + 4

            fatbin_index += 1

    def _find_fatbin_magic(self, data: bytes, start: int) -> int:
        """Find the next occurrence of the fatbin magic in *data* from *start*.

        Returns the offset, or -1 if not found.
        """
        magic_bytes = struct.pack("<I", FATBIN_MAGIC)
        idx = data.find(magic_bytes, start)
        return idx
