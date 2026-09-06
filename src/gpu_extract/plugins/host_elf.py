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
from typing import Any

from loguru import logger

from gpu_extract import _elf
from gpu_extract._safe import MAX_BLOBS_PER_ARTIFACT, Budget, conflicting_extents, input_cost_of, read_slice, u16, u64
from gpu_extract._sections import elf_names
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_clang_bundle import CLANG_OFFLOAD_MAGIC, AmdClangBundleIngestPlugin
from gpu_extract.plugins.amd_offload import describe_code_object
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

# The fixed part of the ELF header, by class. Nothing below it is section
# content: it is the image's own description of itself.
_EHDR_SIZE = {ELFCLASS64: 64, ELFCLASS32: 52}

# A section of this type declares a size but occupies no bytes in the file
# (.bss and, in a cubin, every .nv.shared.*). Its sh_offset is a placeholder,
# so it is neither checked against the file's length nor entered in the extent
# ledger -- real object files can declare a NOBITS extent running past
# their own end and still be correct.
SHT_NOBITS = 8

# Why an extent cannot be trusted. Named rather than boolean so the warning
# says which of the three rules the record broke.
_FAULT_NOBITS = "nobits"
_FAULT_STRUCTURAL = "structural"
_FAULT_OVERRUN = "overrun"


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


def _usable_gpu_sections(
    path: Path,
    hdr: dict[str, Any],
    sections: list[dict[str, Any]],
    file_size: int,
) -> list[tuple[str, int, int]]:
    """Return the GPU sections whose declared file extent this ELF can hold.

    ``sh_offset`` and ``sh_size`` are two fields of a section header, which is
    to say two numbers the input chose.  Read as a slice they were forgiving in
    exactly the wrong way: ``raw[max(0, off) : max(0, off) + max(0, size)]``
    clamps, so a ``.nv_fatbin`` declaring ``[0, 4 GiB)`` came back as whatever
    followed the offset, and one declaring the whole image came back with the
    ELF header, the section table and a neighbouring ``.rodata`` in it -- bytes
    that are not the section's content, handed to the fatbin parser under the
    section's name, with nothing logged at any level.  The same defect was
    proven in :mod:`gpu_extract.plugins.macho_host` and
    :mod:`gpu_extract.plugins.pe_host`; this is the third sibling, and the
    three now apply one rule.

    Three things are required of an extent, each a property of the format
    rather than an arbitrary size ceiling -- a legitimately large section
    passes all three:

    * it starts at or after the end of the ELF header, and does not run into
      the section header table.  Those are the image's own structural
      metadata, not section content.  (ELF differs from its two siblings here:
      a linker puts the section table at the *end* of the file, so the
      structural region is not a single prefix.)
    * it ends within the file;
    * it does not overlap another section's extent, GPU-named or not, so that
      no two records can be the source of the same bytes.

    A record that fails is skipped with a warning naming the offending extents
    rather than clamped: a clamp to EOF still returns bytes belonging to a
    different section under the wrong name, which is the fabrication being
    fixed.  Skipping one record does not cost the sections around it.

    Called by both ``detect()`` and ``extract()``, so the two cannot disagree
    about which sections a file has.
    """
    hdr_end = _EHDR_SIZE.get(hdr.get("ei_class", ELFCLASS64), 52)
    table_start = hdr.get("e_shoff", 0)
    table_end = table_start + len(sections) * hdr.get("e_shentsize", 0)

    # One expression per rule, consulted once. Testing a rule again where the
    # warning is emitted would mean the rule could be deleted from the ledger
    # and the second copy would keep the tests green -- which is how a check
    # ends up enforced in one half of a plugin and not the other.
    faults = [_extent_fault(sec, hdr_end, table_start, table_end, file_size) for sec in sections]
    spans = [
        (sec["sh_offset"], sec["sh_offset"] + sec["sh_size"], idx)
        for idx, sec in enumerate(sections)
        if faults[idx] is None and sec["sh_size"] > 0
    ]
    conflicted = conflicting_extents(spans)

    usable: list[tuple[str, int, int]] = []
    for idx, sec in enumerate(sections):
        name, offset, size = sec["name"], sec["sh_offset"], sec["sh_size"]
        if not _is_gpu_section(name) or size == 0:
            continue
        fault = faults[idx]
        if fault == _FAULT_NOBITS:
            logger.warning(
                "host_elf: {} declares section {!r} as SHT_NOBITS, which occupies no bytes in the file; "
                "there is nothing to extract from it",
                path,
                name,
            )
            continue
        if fault == _FAULT_STRUCTURAL:
            logger.warning(
                "host_elf: {} puts section {!r} at [{}, {}), overlapping the image's own ELF header "
                "([0, {})) or section header table ([{}, {})); those bytes are not section content, "
                "so it is skipped",
                path,
                name,
                offset,
                offset + size,
                hdr_end,
                table_start,
                table_end,
            )
            continue
        if fault == _FAULT_OVERRUN:
            logger.warning(
                "host_elf: {} declares section {!r} as [{}, {}) of a {}-byte file; the extent does not "
                "fit, so it is skipped rather than truncated",
                path,
                name,
                offset,
                offset + size,
                file_size,
            )
            continue
        if idx in conflicted:
            logger.warning(
                "host_elf: {} section {!r} claims [{}, {}), which another section of the same image "
                "also claims; neither can be shown to own those bytes, so it is skipped",
                path,
                name,
                offset,
                offset + size,
            )
            continue
        usable.append((name, offset, size))
    return usable


def _extent_fault(
    sec: dict[str, Any],
    hdr_end: int,
    table_start: int,
    table_end: int,
    file_size: int,
) -> str | None:
    """Name what is wrong with one section's declared file extent, or ``None``.

    The two structural rules and the end-of-file rule, each stated once.  The
    overlap rule is the caller's, because it is a property of the set rather
    than of any one record.
    """
    offset, size = sec["sh_offset"], sec["sh_size"]
    if size == 0:
        return None
    if sec["sh_type"] == SHT_NOBITS:
        return _FAULT_NOBITS
    if offset < hdr_end or (offset < table_end and table_start < offset + size):
        return _FAULT_STRUCTURAL
    if offset > file_size or size > file_size - offset:
        return _FAULT_OVERRUN
    return None


# Refuse rather than die. A host ELF this large is not something to load into
# memory on the strength of a four-byte magic.
_MAX_HOST_ELF_BYTES = 2 * 1024 * 1024 * 1024

_PLUGIN_NAME = "host_elf"


def _restamp(blob: GPUCodeBlob, delegate: str, producer: str = _PLUGIN_NAME) -> GPUCodeBlob:
    """Name the producing plugin on the blob, and the delegate as a variant.

    ``extraction_method`` is documented as "plugin that produced this", and a
    caller reads it to know which plugin to point at the file again.  The
    nested parsers stamp their own names, so a blob lifted out of a host ELF
    came back claiming ``"fatbin"`` -- a plugin that does not detect the host
    binary it was named against.  Which parser did the inner work is still
    worth knowing, so it moves to ``container_metadata`` with the rest of the
    provenance.

    *producer* is that plugin.  It is not always this one: an object inside an
    ``ar`` archive is walked by this module's section reader on
    :mod:`~gpu_extract.plugins.ar_archive`'s behalf, and stamping ``host_elf``
    there would point a caller at a plugin that does not detect a ``.a`` --
    the same falsehood this function exists to prevent, one level further out.
    """
    blob.extraction_method = producer
    blob.container_metadata = dict(blob.container_metadata)
    blob.container_metadata["extraction_variant"] = delegate
    return blob


def _enrich_amd_code_object(blob: GPUCodeBlob, *, section_name: str, section_offset: int) -> GPUCodeBlob:
    """Add what the AMD code-object reader knows to a blob carved from a bundle.

    A ``.hip_fatbin`` inside a host ELF was being carved twice: here, through
    the bundle's own directory of (offset, size, triple), and again by
    :mod:`gpu_extract.plugins.amd_offload` scanning the same section for ELF
    magic.  Same bytes, same ``blob_id``, *disjoint* metadata -- six keys one
    way, five the other -- so anything deduplicating by ``blob_id`` kept one
    copy and threw the other's provenance away.

    The bundle directory is the better carve (exact extents and an
    authoritative triple, rather than a magic search and an inferred length),
    so ``amd_offload`` stands down for a bundle-carrying section and this path
    picks up what only it knew: ``e_flags``, the decoded HSA note, the kernel
    symbols, and the section the object came out of.  The surviving blob is
    strictly richer than either copy that preceded it.

    The HSA note also outranks the bundle triple for ``target_arch`` when the
    two disagree: the note is written inside the object, the triple beside it.
    """
    if blob.vendor != "amd" or not blob.raw_bytes:
        return blob

    gfx_target, metadata = describe_code_object(blob.raw_bytes, f"{blob.source_artifact.name}:{section_name}")
    merged = dict(metadata)
    # Bundle provenance wins any name collision: it describes the carve, and
    # the carve is what this path did.
    merged.update(blob.container_metadata)
    merged["host_section"] = section_name
    bundle_offset = blob.container_metadata.get("clang_bundle_offset")
    if isinstance(bundle_offset, int):
        merged["embedded_offset"] = section_offset + bundle_offset
    blob.container_metadata = merged

    # ``target_id`` is set only when the object's own HSA note named a target.
    if "target_id" in metadata and gfx_target.startswith("gfx"):
        if blob.target_arch != gfx_target:
            logger.debug(
                "host_elf: {} bundle triple says {!r}, the object's HSA note says {!r}; using the note",
                blob.source_artifact.name,
                blob.target_arch,
                gfx_target,
            )
        blob.target_arch = gfx_target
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

        budget = Budget(
            len(raw),
            what=f"host ELF {source_path.name}",
            max_blobs=MAX_BLOBS_PER_ARTIFACT,
        )

        for sec_name, sec_offset, sec_size in gpu_sections:
            logger.debug(
                "Processing GPU section '{}' at offset {} (size {})",
                sec_name,
                sec_offset,
                sec_size,
            )
            # _gpu_sections has already checked this extent against the file's
            # length and dropped anything that did not fit. read_slice checks
            # it again against the bytes actually in hand: the length used for
            # validation came from stat(), and a file rewritten between that
            # call and this read can be shorter than it was. A raw slice would
            # quietly hand back whatever survived and emit it as the section.
            try:
                sec_data = read_slice(
                    raw,
                    sec_offset,
                    sec_size,
                    f"host_elf: {source_path.name} section {sec_name!r}",
                )
            except ExtractError as exc:
                logger.warning("host_elf: {}; skipping the section", exc)
                continue

            # The section may contain one or more fatbin containers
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

    def extract_from_bytes(
        self,
        data: bytes,
        *,
        source_path: Path,
        extraction_prefix_head: tuple[str, ...] = (),
        budget: Budget | None = None,
        producer: str = _PLUGIN_NAME,
    ) -> Iterator[GPUCodeBlob]:
        """Yield the GPU blobs in an ELF image already held in memory.

        :meth:`extract` reads the section table straight off disk, which is
        right for a file.  An object inside an ``ar`` archive is not a file --
        it is a run of bytes in the middle of one -- and the alternative to
        this was for the archive reader to grow its own copy of the section
        walk.  Three host formats already share one rule here precisely
        because separate copies drift; a fourth would undo that.

        *budget* lets the caller account across a whole archive instead of
        per member, so a thousand small objects cannot each get a fresh
        allowance.
        """
        try:
            hdr = _elf.parse_elf_header(data)
            sections = _elf.parse_section_headers(data, hdr)
            _elf.resolve_section_names(data, sections, hdr.get("e_shstrndx", 0))
        except ExtractError as exc:
            logger.warning("host_elf: unreadable section table in {}: {}", source_path, exc)
            return

        for sec_name, sec_offset, sec_size in _usable_gpu_sections(source_path, hdr, sections, len(data)):
            try:
                sec_data = read_slice(
                    data,
                    sec_offset,
                    sec_size,
                    f"host_elf: {source_path.name} section {sec_name!r}",
                )
            except ExtractError as exc:
                logger.warning("host_elf: {}; skipping the section", exc)
                continue

            for blob in self._dispatch_section_payload(
                sec_data,
                source_path=source_path,
                section_name=sec_name,
                extraction_prefix_head=extraction_prefix_head,
                producer=producer,
            ):
                if budget is not None:
                    budget.take(
                        len(blob.raw_bytes),
                        input_cost=input_cost_of(blob.container_metadata, len(blob.raw_bytes)),
                    )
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
                hdr, sections = _elf.read_sections_from_file(fh, size)
        except ExtractError as exc:
            # A malformed section table is an internal failure, not a
            # negative match; say so rather than reporting "no GPU code".
            logger.warning("host_elf: {} has an unreadable section table: {}", path, exc)
            return []
        except OSError as exc:
            logger.warning("host_elf: read failed for {}: {}", path, exc)
            return []

        return _usable_gpu_sections(path, hdr, sections, size)

    def _dispatch_section_payload(
        self,
        sec_data: bytes,
        *,
        source_path: Path,
        section_name: str,
        extraction_prefix_head: tuple[str, ...] = (),
        producer: str = _PLUGIN_NAME,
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
            extraction_prefix_head=extraction_prefix_head,
        ):
            yield _restamp(blob, "fatbin", producer)

        bundle_off = sec_data.find(CLANG_OFFLOAD_MAGIC)
        if bundle_off != -1:
            for blob in self._clang_bundle_plugin.extract_from_bytes(
                sec_data[bundle_off:],
                source_path=source_path,
                extraction_prefix=[source_path.name, *extraction_prefix_head, section_name],
            ):
                yield _enrich_amd_code_object(
                    _restamp(blob, "amd_clang_bundle", producer),
                    section_name=section_name,
                    section_offset=bundle_off,
                )

    def _extract_fatbins_from_section(
        self,
        sec_data: bytes,
        *,
        source_path: Path,
        section_name: str,
        extraction_prefix_head: tuple[str, ...] = (),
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
                fatbin_total = u64(sec_data, magic_pos + 8, "<", "embedded fatbin total size")
                fatbin_header_size = u16(sec_data, magic_pos + 6, "<", "embedded fatbin header size")
                fatbin_end = magic_pos + fatbin_header_size + fatbin_total

                # Clamp to section bounds
                if fatbin_end > len(sec_data):
                    fatbin_end = len(sec_data)

                fatbin_data = sec_data[magic_pos:fatbin_end]
            else:
                fatbin_data = sec_data[magic_pos:]

            extraction_prefix = [
                source_path.name,
                *extraction_prefix_head,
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
