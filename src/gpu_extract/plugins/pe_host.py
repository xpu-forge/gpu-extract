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

from gpu_extract._safe import MAX_BLOBS_PER_ARTIFACT, Budget, conflicting_extents, input_cost_of, read_slice, unpack_at
from gpu_extract._sections import pe_names
from gpu_extract.exceptions import ExtractError, UnsupportedFormatError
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

# The ``PE\0\0`` signature plus IMAGE_FILE_HEADER is 24 bytes and one
# IMAGE_SECTION_HEADER is 40; both sizes are fixed by the PE/COFF
# specification. Together with e_lfanew and SizeOfOptionalHeader they give the
# end of the section table, which is the first offset a section's raw data may
# occupy.
_PE_SIG_AND_COFF_SIZE = 24
_SECTION_HEADER_SIZE = 40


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

        The section list it asks for is the validated one :meth:`extract`
        works from, so a PE whose only GPU-named section declares an extent
        the file cannot hold is not claimed here either -- the two agree on
        every input rather than one of them promising bytes the other
        refuses to produce.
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

        try:
            return bool(self._gpu_sections(source_path))
        except UnsupportedFormatError as exc:
            # pefile is an optional dependency and this plugin cannot read a
            # PE without it. detect() answers "should extract() be called",
            # and without the parser the answer is no -- but said out loud,
            # because the file may well have carried GPU code. The blanket
            # ``except Exception`` this replaces reported "no GPU code here"
            # for every internal failure, missing pefile included.
            logger.warning("pe_host: {}", exc)
            return False
        except ExtractError as exc:
            logger.warning("pe_host: {} is not a readable PE: {}", source_path, exc)
            return False

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Yield one blob per recognized GPU section payload.

        Raises :class:`~gpu_extract.exceptions.UnsupportedFormatError` when
        ``pefile`` is not installed, and :class:`ExtractError` when the file is
        not a readable PE.
        """
        sections = self._gpu_sections(source_path)
        if not sections:
            return
        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read PE file {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"PE file {source_path} does not fit in memory") from exc

        budget = Budget(len(raw), what=f"PE {source_path.name}", max_blobs=MAX_BLOBS_PER_ARTIFACT)

        for sec_name, sec_offset, sec_size in sections:
            # _gpu_sections has already checked this extent against the file's
            # length, and dropped anything that did not fit. read_slice checks
            # it again against the bytes actually in hand: the length used for
            # validation came from stat(), and a file rewritten between that
            # call and this read can be shorter than it was. A raw slice would
            # quietly hand back whatever survived and emit it as the section.
            try:
                sec_data = read_slice(
                    raw,
                    sec_offset,
                    sec_size,
                    f"pe_host: {source_path.name} section {sec_name!r}",
                )
            except ExtractError as exc:
                logger.warning("pe_host: {}; skipping the section", exc)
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
                budget.take(
                    len(blob.raw_bytes),
                    input_cost=input_cost_of(blob.container_metadata, len(blob.raw_bytes)),
                )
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

    def _gpu_sections(self, path: Path) -> list[tuple[str, int, int]]:
        """Return ``[(name, offset, size), ...]`` for this PE's usable GPU sections.

        Shared by :meth:`detect` and :meth:`extract` so the two answer the same
        question, and the single place a section's declared file extent is
        checked before anything slices the file with it.

        ``PointerToRawData`` and ``SizeOfRawData`` are two fields of a section
        header, which is to say two numbers the input chose. Sliced straight
        out of the file they are forgiving in exactly the wrong way: a section
        header pointing at offset 0 for the length of the file handed back the
        whole image as that section's payload, and one declaring four
        gigabytes handed back whatever followed the offset, silently truncated
        to the end of the file, with nothing logged at any level. Either way
        the bytes emitted are not the section's contents but are labelled as
        if they were.

        Three things are required of an extent, each a property of the format
        rather than a size ceiling -- a legitimately large section passes all
        three:

        * it starts at or after the end of the section table, because the DOS
          stub, the COFF and optional headers and the table itself are the
          image's own bookkeeping and not section content;
        * it ends within the file;
        * it does not overlap any other section of the image, GPU-named or
          not, so that no two headers can be the source of the same bytes.

        A section that fails is dropped with a warning rather than aborting the
        file, so one malformed header does not cost the sections around it. A
        section with no raw data (``SizeOfRawData == 0``, e.g. ``.bss``) is
        skipped silently; it carries no bytes to misattribute.
        """
        pe = self._load_pe_headers(path)
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Cannot stat PE file {path}: {exc}") from exc

        headers = list(pe.sections)
        try:
            headers_end = (
                int(pe.DOS_HEADER.e_lfanew)
                + _PE_SIG_AND_COFF_SIZE
                + int(pe.FILE_HEADER.SizeOfOptionalHeader)
                + _SECTION_HEADER_SIZE * len(headers)
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ExtractError(f"PE file {path} has no usable header geometry: {type(exc).__name__}: {exc}") from exc

        extents: list[tuple[str, int, int]] = []
        for section in headers:
            name = self._section_name(section)
            try:
                offset = int(section.PointerToRawData)
                size = int(section.SizeOfRawData)
            except (AttributeError, TypeError, ValueError) as exc:
                logger.warning("pe_host: {} section {!r} has unreadable raw-data fields: {}", path, name, exc)
                offset, size = 0, 0
            extents.append((name, offset, size))

        spans: list[tuple[int, int, int]] = []
        fits: list[bool] = []
        for _name, offset, size in extents:
            ok = size > 0 and headers_end <= offset <= file_size and size <= file_size - offset
            fits.append(ok)
            if ok:
                spans.append((offset, offset + size, len(fits) - 1))
        conflicted = conflicting_extents(spans)

        usable: list[tuple[str, int, int]] = []
        for idx, (name, offset, size) in enumerate(extents):
            if not _is_gpu_section(name) or size == 0:
                continue
            if offset < headers_end:
                logger.warning(
                    "pe_host: {} puts section {!r} at offset {}, inside the image's own headers and "
                    "section table (which end at {}); those bytes are not section content, so it is skipped",
                    path,
                    name,
                    offset,
                    headers_end,
                )
                continue
            if not fits[idx]:
                logger.warning(
                    "pe_host: {} declares section {!r} as [{}, {}) of a {}-byte file; the extent does not "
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
                    "pe_host: {} section {!r} claims [{}, {}), which another section of the same image "
                    "also claims; neither can be shown to own those bytes, so it is skipped",
                    path,
                    name,
                    offset,
                    offset + size,
                )
                continue
            usable.append((name, offset, size))
        return usable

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

    @staticmethod
    def _import_pefile():  # type: ignore[no-untyped-def]
        """Return the ``pefile`` module, or say which extra installs it.

        A bare ``ImportError`` used to leave :meth:`extract` -- an exception
        type this package's callers are not asked to handle, naming a module
        rather than the thing to install. ``UnsupportedFormatError`` is what
        this case is for: the input *is* a container this package recognises,
        it just cannot be unpacked as configured.
        """
        try:
            import pefile
        except ImportError as exc:
            raise UnsupportedFormatError(
                "reading Windows PE binaries needs the 'pefile' package: install gpu-extract[pe]"
            ) from exc
        return pefile

    @classmethod
    def _load_pe_headers(cls, path: Path):  # type: ignore[no-untyped-def]
        pefile = cls._import_pefile()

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
