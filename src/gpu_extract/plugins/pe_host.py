# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for Windows PE host binaries with embedded GPU code.

Windows applications that use CUDA / HIP / oneAPI link the device code
into named sections of a PE ``.exe`` or ``.dll``, exactly the way the
Linux toolchains do with ELF.  Section names are broadly the same:

* ``.nv_fatbin`` / ``.nvFatBinSegment`` / ``__nv_relfatbin``
* ``.hip_fatbin`` / ``__hip_fatbin``
* ``.omp_offloading*`` / ``.sycl_offload*`` / ``__sycl_offload_entries``
* a raw ``__CLANG_OFFLOAD_BUNDLE__`` container may also appear.

This plugin recognizes the PE envelope and uses the reusable
``extract_from_bytes`` entry points on the existing fatbin and
AMD-clang-bundle plugins so we don't duplicate fatbin or bundle
parsing.  Non-GPU sections are ignored.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract._safe import Budget, unpack_at
from gpu_extract._sections import pe_names
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_clang_bundle import CLANG_OFFLOAD_MAGIC, AmdClangBundleIngestPlugin
from gpu_extract.plugins.fatbin import FATBIN_MAGIC, FatbinIngestPlugin
from gpu_extract.types import GPUCodeBlob

PE_DOS_MAGIC = b"MZ"
# FATBIN_MAGIC is a little-endian uint32 in fatbin.py; express it as bytes for
# searching inside arbitrary section payloads.
FATBIN_MAGIC_LE = FATBIN_MAGIC.to_bytes(4, "little")

# Section names that might carry embedded GPU device code.  Matched as
# prefixes since Windows toolchains sometimes append a suffix
# (e.g. ``.nv_fatbin.1`` when splitting).
#
# PE section names are stored in an 8-byte field.  Real MSVC-linked
# binaries use the ``/N`` indirection into the COFF string table for
# longer names, which ``pefile`` decodes transparently.  But raw
# 8-char truncations still appear in stripped binaries and in
# hand-assembled files, so we list both forms.
#: Full names and their 8-character truncations, derived from the shared table.
_GPU_SECTION_PREFIXES: tuple[str, ...] = tuple(sorted(pe_names()))


# A PE's DOS stub, COFF header, optional header and section table all sit at
# the front. detect() reads exactly that window instead of handing the whole
# file to pefile, which mapped it in.
_MAX_PE_HEADER_BYTES = 16 * 1024 * 1024
_MAX_PE_BYTES = 2 * 1024 * 1024 * 1024


class PeHostIngestPlugin:
    """Ingest plugin for Windows PE host binaries (.dll, .exe) with GPU code."""

    name: str = "pe_host"
    supported_extensions: set[str] = {".dll", ".exe", ".sys", ""}
    supported_magic_bytes: list[bytes] = [PE_DOS_MAGIC]

    def __init__(self) -> None:
        # Reuse existing parsers instead of duplicating them.
        self._fatbin = FatbinIngestPlugin()
        self._clang_bundle = AmdClangBundleIngestPlugin()

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if *content_head* is a PE that carries GPU sections.

        A valid PE starts with the ``MZ`` DOS stub followed -- at the
        offset stored at byte 0x3C -- by the ``PE\\0\\0`` signature.  We
        check both to avoid false positives on any file that happens to
        start with ``MZ`` (e.g. the fossil scheme format).  We also
        require the file to contain at least one of our recognized GPU
        section-name prefixes before firing; a plain Windows binary
        with no GPU code is out of scope.
        """
        if len(content_head) < 0x40 or content_head[:2] != PE_DOS_MAGIC:
            return False
        e_lfanew = int.from_bytes(content_head[0x3C:0x40], "little")
        # PE signature must be inside the head we already have OR we
        # have to read more of the file.  A caller is only obliged to
        # pass the first 1024 bytes (see ``IngestPlugin.detect``), and
        # a fat DOS stub can push the PE header past that, so fall back
        # to a second read.
        if 0 <= e_lfanew + 4 <= len(content_head):
            pe_sig = content_head[e_lfanew : e_lfanew + 4]
        else:
            try:
                with source_path.open("rb") as fh:
                    fh.seek(e_lfanew)
                    pe_sig = fh.read(4)
            except OSError:
                return False
        if pe_sig != b"PE\x00\x00":
            return False

        return bool(self._gpu_section_names(source_path))

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Yield one blob per recognized GPU section payload."""
        pe = self._load_pe_headers(source_path)
        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read PE file {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"PE file {source_path} does not fit in memory") from exc

        budget = Budget(len(raw), what=f"PE {source_path.name}")

        for section in pe.sections:
            sec_name = self._section_name(section)
            if not _is_gpu_section(sec_name):
                continue

            sec_offset = int(section.PointerToRawData)
            sec_size = int(section.SizeOfRawData)
            sec_data = raw[sec_offset : sec_offset + sec_size]
            if not sec_data:
                continue

            # One {} over .hex(), not four {:02x} over unpacked bytes: loguru
            # formats the message before any handler's catch= can intervene, so
            # a section of one to three bytes raised IndexError straight out of
            # this call. fatbin.py already logs its head this way.
            logger.debug(
                "PE section {!r} at offset {} size {} starts {}",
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
                budget.take(len(blob.raw_bytes))
                yield blob

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _dispatch_section_payload(
        self,
        sec_data: bytes,
        *,
        source_path: Path,
        section_name: str,
    ) -> Iterator[GPUCodeBlob]:
        """Identify the embedded payload by its magic and hand off to the
        right existing parser."""
        # Scan for the first recognized magic anywhere in the section -- PE
        # sections are often padded with zero-headers, and the real payload
        # sometimes doesn't start at offset 0.
        fatbin_off = sec_data.find(FATBIN_MAGIC_LE)
        bundle_off = sec_data.find(CLANG_OFFLOAD_MAGIC)

        if fatbin_off != -1:
            for blob in self._fatbin.extract_from_bytes(
                sec_data[fatbin_off:],
                source_path=source_path,
                extraction_prefix=[source_path.name, f"pe_section:{section_name}"],
            ):
                yield self._own(blob)

        if bundle_off != -1:
            # Parse the bundle in memory.  This used to spill the section to a
            # temporary file in the *input's own directory* -- out of scope for
            # a tool pointed at malware samples, fatal on a read-only
            # directory, and, since the file was named ``*.co``, an extension
            # another plugin claims, a rescan would re-ingest the residue left
            # behind by a kill.  The random temp name also leaked into the
            # emitted ``extraction_path``.
            for blob in self._clang_bundle.extract_from_bytes(
                sec_data[bundle_off:],
                source_path=source_path,
                extraction_prefix=[source_path.name, f"pe_section:{section_name}"],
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

    def _gpu_section_names(self, path: Path) -> list[str]:
        """Return the recognized GPU section names in this PE.

        Shared by :meth:`detect` and, indirectly, :meth:`extract`, so the two
        answer the same question.  The blanket ``except Exception`` this
        replaces reported "no GPU code here" for every internal failure --
        including a missing ``pefile`` -- so a genuine GPU binary was silently
        skipped rather than reported.
        """
        try:
            pe = self._load_pe_headers(path)
        except ExtractError as exc:
            logger.warning("pe_host: {} is not a readable PE: {}", path, exc)
            return []
        except ImportError:
            logger.warning(
                "pe_host: pefile is not installed, so {} cannot be checked for GPU sections; " "install the 'pe' extra",
                path,
            )
            return []
        return [self._section_name(sec) for sec in pe.sections if _is_gpu_section(self._section_name(sec))]

    @staticmethod
    def _section_name(section: object) -> str:
        try:
            raw_name = section.Name  # type: ignore[attr-defined]
        except AttributeError:
            return ""
        if isinstance(raw_name, bytes):
            return raw_name.rstrip(b"\x00").decode("ascii", errors="replace")
        return str(raw_name)

    @staticmethod
    def _header_window(path: Path) -> bytes:
        """Read just the DOS stub, COFF/optional headers and section table.

        ``pefile.PE(str(path))`` reads the entire file; on a multi-gigabyte
        input that is a memory-exhaustion primitive reachable from ``detect``,
        which :mod:`gpu_extract.base` documents as a cheap sniff.
        """
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Cannot stat PE file {path}: {exc}") from exc
        if size > _MAX_PE_BYTES:
            raise ExtractError(f"PE file {path} is {size} bytes, past the {_MAX_PE_BYTES}-byte cap")
        try:
            with path.open("rb") as fh:
                dos = fh.read(0x40)
                if len(dos) < 0x40:
                    raise ExtractError(f"PE file {path} is too short for a DOS header")
                e_lfanew = int.from_bytes(dos[0x3C:0x40], "little")
                fh.seek(e_lfanew)
                coff = fh.read(24)
                if len(coff) < 24:
                    raise ExtractError(f"PE file {path} has no COFF header at 0x{e_lfanew:x}")
                n_sections = unpack_at(coff, 6, "<H", "PE NumberOfSections")[0]
                opt_size = unpack_at(coff, 20, "<H", "PE SizeOfOptionalHeader")[0]
                window = e_lfanew + 24 + opt_size + 40 * n_sections
                if window > _MAX_PE_HEADER_BYTES:
                    raise ExtractError(
                        f"PE file {path} declares a {window}-byte header area, "
                        f"past the {_MAX_PE_HEADER_BYTES}-byte cap"
                    )
                fh.seek(0)
                return fh.read(window)
        except OSError as exc:
            raise ExtractError(f"Failed to read PE file {path}: {exc}") from exc

    @classmethod
    def _load_pe_headers(cls, path: Path):  # type: ignore[no-untyped-def]
        import pefile

        data = cls._header_window(path)
        try:
            return pefile.PE(data=data, fast_load=True)
        except pefile.PEFormatError as exc:
            raise ExtractError(f"Not a valid PE file {path}: {exc}") from exc
        except (struct.error, IndexError, ValueError) as exc:
            # pefile is not uniformly careful about short or contradictory
            # headers; whatever it throws, only ExtractError leaves here.
            raise ExtractError(f"Malformed PE headers in {path}: {type(exc).__name__}: {exc}") from exc


def _is_gpu_section(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in _GPU_SECTION_PREFIXES)
