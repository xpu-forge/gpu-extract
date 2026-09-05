# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for AMD GPU code objects and HIP fat binaries.

Handles two formats:

1. **Standalone AMD code objects** (``.co``): ELF binaries with
   ``e_machine == 224`` (``EM_AMDGPU``).  The GFX target is encoded
   in the ELF e_flags field.

2. **HIP fat binaries**: Host x86 ELFs containing ``.hip_fatbin``
   sections with embedded AMD code objects.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

from gpu_extract import _elf
from gpu_extract._safe import Budget, u16, u32, u64
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_clang_bundle import CLANG_OFFLOAD_MAGIC
from gpu_extract.types import GPUCodeBlob

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EM_AMDGPU = 224
EM_X86_64 = 62
EM_AARCH64 = 183

ELF_MAGIC = b"\x7fELF"

# ELF identification constants
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1  # little-endian
ELFDATA2MSB = 2  # big-endian

# ELF section header types
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_NOTE = 7

# AMDGPU-specific ELF note types (from llvm/BinaryFormat/ELF.h).
# NT_AMDGPU_METADATA carries the MSGPACK-encoded HSA metadata blob.
NT_AMDGPU_METADATA = 0x20
# Legacy HSA code object v2 notes (YAML, deprecated; we surface them opaquely).
NT_AMD_HSA_CODE_OBJECT_METADATA = 0xA
NT_AMD_HSA_ISA_NAME = 0xB
SHT_NOTE = 7

# ELF symbol binding / type (from st_info byte)
STT_FUNC = 2
STB_GLOBAL = 1

# Section names that indicate HIP fat binary content
# An ELF magic is four bytes, so it turns up by chance in any large binary
# payload. A candidate that fails validation advances the scan by four bytes,
# which keeps the walk linear but still lets a section of dense magics cost a
# second per few megabytes; real sections hold a handful of code objects.
_MAX_EMBEDDED_ELF_CANDIDATES = 100_000

# How many section headers one embedded-ELF candidate may be sized from.
#
# ``e_shnum`` is a 16-bit field read straight out of candidate bytes, so it can
# claim 65,535 sections -- and the sizing loop below runs once per ELF magic in
# the section, up to _MAX_EMBEDDED_ELF_CANDIDATES of them.  That product is
# quadratic in the input: a 4 MB host binary whose GPU section is a field of
# ELF magics measured at roughly 90 minutes.  Real AMD code objects carry a few
# dozen sections; 1,024 is far above anything in the corpus and turns the
# product back into something linear enough to walk.
_MAX_EMBEDDED_SECTIONS = 1024

# A clang offload bundle puts its magic at the very start of the section.
# Bounding the search keeps a large section from being rescanned for it.
_BUNDLE_MAGIC_SEARCH_BYTES = 4096

# Section names that indicate HIP fat binary content
HIP_FATBIN_SECTIONS = frozenset(
    {
        ".hip_fatbin",
        ".hipFatBinSegment",
        "__hip_fatbin",
    }
)

# detect() walks a host ELF's section table rather than reading the file in.
# A host binary past this size is not something to open a section walk on
# from what base.py documents as a cheap sniff.
_MAX_HOST_ELF_BYTES = 2 * 1024 * 1024 * 1024

# ---------------------------------------------------------------------------
# ELF e_flags -> GFX target mapping
# ---------------------------------------------------------------------------

# EF_AMDGPU_MACH_* (low byte of e_flags) -> target.
#
# Every entry below was read off a real code object whose target is named in
# its own filename, across the ROCm/Tensile corpus. The table this replaces was
# wrong for 25 of the 51 objects checked -- it had the GFX8 block shifted by two
# and put the GFX9 range where GFX11 actually lives, so 0x40 (gfx940, CDNA3)
# came back as gfx1101, an RDNA3 consumer part. That was survivable only
# because the HSA-note override usually corrects it; strip the note, or lose
# msgpack, and the wrong answer is the answer.
#
# tests/test_mach_table.py holds all 38 entries against a golden copy and
# cross-checks 0x2c, 0x40 and 0x41 against the committed corpus. Be precise
# about what that buys: three entries rest on real code objects that name
# their own target, and the other 35 rest on a change detector. A golden copy
# catches an accidental edit; it cannot catch an entry that was wrong when it
# was written. The earlier version of this comment claimed the corpus pinned
# the table, which was true of two entries out of 38.
_AMDGPU_MACH_TO_GFX: dict[int, str] = {
    0x22: "gfx700",
    0x23: "gfx701",
    0x24: "gfx702",
    0x25: "gfx703",
    0x26: "gfx704",
    0x28: "gfx801",
    0x29: "gfx802",
    0x2A: "gfx803",
    0x2B: "gfx810",
    0x2C: "gfx900",
    0x2D: "gfx902",
    0x2E: "gfx904",
    0x2F: "gfx906",
    0x30: "gfx908",
    0x31: "gfx909",
    0x32: "gfx90c",
    0x33: "gfx1010",
    0x34: "gfx1011",
    0x35: "gfx1012",
    0x36: "gfx1030",
    0x37: "gfx1031",
    0x38: "gfx1032",
    0x39: "gfx1033",
    0x3B: "gfx705",
    0x3C: "gfx805",
    0x3D: "gfx1035",
    0x3E: "gfx1034",
    0x3F: "gfx90a",
    0x40: "gfx940",
    0x41: "gfx1100",
    0x42: "gfx1013",
    0x43: "gfx1150",
    0x44: "gfx1103",
    0x45: "gfx1036",
    0x46: "gfx1101",
    0x47: "gfx1102",
    0x4B: "gfx941",
    0x4C: "gfx942",
}


def iter_elf_notes(note_bytes: bytes) -> Iterator[tuple[str, int, bytes]]:
    """Yield ``(name, type, descriptor_bytes)`` for each entry in an ELF NOTE
    section payload.

    AMDGPU code objects are always little-endian (AMDGPU is an LE ISA);
    we hardcode ``<`` accordingly.  Names and descriptors are 4-byte aligned.

    Public because :mod:`gpu_extract.plugins.ze_binary` reads Intel's
    ``.note.intelgt.compat`` with it -- also a little-endian ELF note. It
    belongs in :mod:`gpu_extract._elf` alongside the rest of the shared ELF
    walk; it lives here until that module can take it.
    """
    pos = 0
    while pos + 12 <= len(note_bytes):
        try:
            namesz, descsz, note_type = struct.unpack_from("<III", note_bytes, pos)
        except struct.error:
            return
        if namesz == 0 and descsz == 0:
            return
        name_start = pos + 12
        name_end = name_start + namesz
        if name_end > len(note_bytes):
            return
        name = note_bytes[name_start:name_end].rstrip(b"\0").decode("ascii", errors="replace")
        desc_start = (name_end + 3) & ~3
        desc_end = desc_start + descsz
        if desc_end > len(note_bytes):
            return
        desc = note_bytes[desc_start:desc_end]
        yield name, note_type, desc
        pos = (desc_end + 3) & ~3


def _split_target_id(target_id: str) -> tuple[str, list[str]]:
    """Split an AMDGPU target id into its processor and its feature list.

    ``gfx90a:xnack+`` is one processor with one feature switched on, not a
    processor named ``gfx90a:xnack``. The code this replaces called
    ``str.strip(":+")``, which removes a *character set* from both ends
    rather than a suffix: ``gfx90a:xnack+`` came back as ``gfx90a:xnack``
    and ``gfx908:xnack-`` came back unchanged, so one kernel built three
    ways produced three different ``target_arch`` values and nothing
    downstream could tell they were the same processor.

    The features are not thrown away -- they decide whether the code can run
    on a given queue -- they move to ``container_metadata`` where they belong.
    """
    processor, _, rest = target_id.partition(":")
    features = [feature for feature in rest.split(":") if feature]
    return processor.strip(), features


def parse_gfx_target(data: bytes) -> str:
    """Name the GFX target in an AMD code object's ``e_flags``, or ``"unknown"``."""
    ei_class, endian, _ = _elf.elf_params(data)
    # e_flags sits at 48 in a 64-bit header and 36 in a 32-bit one.
    offset = 48 if ei_class == ELFCLASS64 else 36
    try:
        flags = u32(data, offset, endian, "AMD code object e_flags")
    except ExtractError:
        return "unknown"

    return _AMDGPU_MACH_TO_GFX.get(flags & 0xFF, "unknown")


def apply_hsa_target_override(data: bytes, gfx_target: str, metadata: dict[str, Any], what: str) -> str:
    """Return the target the code object's own HSA note names, if it has one.

    The ``e_flags`` mach value is not always a reliable GFX identifier -- the
    encoding is compiler-version-dependent and occasionally wrong for
    pre-release targets -- so when the HSA metadata NOTE is present it carries
    the authoritative target triple and wins.

    This used to live inline in the standalone-code-object path and nowhere
    else, so every code object lifted out of a HIP host binary was labelled
    from ``e_flags`` alone, the source the table above is documented as not
    trusting.  Patching a real ``saxpy_gfx940.co``'s ``e_flags`` low byte to
    ``0x41`` and leaving its HSA note saying gfx940 made the two paths
    disagree about one file: ``gfx940`` standalone, ``gfx1100`` embedded.
    It is one override, so it belongs in one place that both paths call.

    *metadata* is updated in place with ``target_id`` and, when the triple
    carries them, ``target_features``.
    """
    hsa = metadata.get("hsa")
    if not isinstance(hsa, dict):
        return gfx_target

    hsa_target = hsa.get("amdhsa.target")
    if not isinstance(hsa_target, str) or "--" not in hsa_target:
        return gfx_target

    target_id = hsa_target.rsplit("--", 1)[-1].strip()
    hsa_gfx, features = _split_target_id(target_id)
    if not hsa_gfx.startswith("gfx"):
        return gfx_target

    if gfx_target not in ("unknown", hsa_gfx):
        logger.debug(
            "AMD code object {}: e_flags gfx {!r} disagrees with HSA target {!r}; using HSA",
            what,
            gfx_target,
            hsa_gfx,
        )
    metadata["target_id"] = target_id
    if features:
        metadata["target_features"] = features
    return hsa_gfx


def describe_code_object(data: bytes, what: str = "code object") -> tuple[str, dict[str, Any]]:
    """Return ``(target_arch, metadata)`` for one AMD GPU code object.

    The single answer to "what is this object and what does it target",
    wherever the bytes came from: a standalone ``.co``, a byte-scanned host
    ELF section, or an entry lifted out of a clang offload bundle by
    :mod:`gpu_extract.plugins.host_elf`.
    """
    metadata = parse_code_object_metadata(data)
    gfx_target = apply_hsa_target_override(data, parse_gfx_target(data), metadata, what)
    return gfx_target, metadata


class AmdOffloadIngestPlugin:
    """Ingest plugin for AMD GPU code objects and HIP fat binaries."""

    name: str = "amd_offload"
    supported_extensions: set[str] = {".co", ".elf", ".so", ".out", ""}
    supported_magic_bytes: list[bytes] = [b"\x7fELF"]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if *content_head* is an AMD code object or HIP fatbin."""
        if len(content_head) < 20:
            return False
        if content_head[:4] != ELF_MAGIC:
            return False

        ei_data = content_head[5]
        fmt = "<H" if ei_data == ELFDATA2LSB else ">H"
        try:
            e_machine = struct.unpack_from(fmt, content_head, 18)[0]
        except struct.error:
            return False

        # Case 1: Standalone AMD code object
        if e_machine == EM_AMDGPU:
            return True

        # Case 2: Host ELF that may contain HIP fat binary sections.
        if e_machine in (EM_X86_64, EM_AARCH64):
            return self._has_hip_sections(source_path)

        return False

    def _has_hip_sections(self, source_path: Path) -> bool:
        """Return whether this host ELF carries a HIP fat binary section.

        The check used to be ``sec_name.encode() in content_head``, over the
        first kilobyte. ELF keeps section names in ``.shstrtab``, which the
        linker places near the *end* of the file -- offset 23688 of a 26 KB
        ROCm binary, and megabytes in on a real application -- so the literal
        was never in the window and no plugin claimed a genuine HIP host
        binary. ``extract()`` on the very same file walked the section table
        and yielded its code objects perfectly.

        This walks the same table, seeking rather than reading the file in, so
        it stays as cheap as :mod:`gpu_extract.base` says ``detect`` must be.
        """
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            logger.warning("amd_offload: cannot stat {}: {}", source_path, exc)
            return False
        if size > _MAX_HOST_ELF_BYTES:
            logger.warning(
                "amd_offload: {} is {} bytes, past the {}-byte cap; not scanning it",
                source_path,
                size,
                _MAX_HOST_ELF_BYTES,
            )
            return False

        try:
            with source_path.open("rb") as fh:
                _hdr, sections = _elf.read_sections_from_file(fh, size)
        except ExtractError as exc:
            # A malformed section table is an internal failure, not a
            # negative match; say so rather than reporting "no GPU code".
            logger.warning("amd_offload: {} has an unreadable section table: {}", source_path, exc)
            return False
        except OSError as exc:
            logger.warning("amd_offload: read failed for {}: {}", source_path, exc)
            return False

        return any(sec["name"] in HIP_FATBIN_SECTIONS for sec in sections)

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Read a file and yield GPUCodeBlob instances for AMD GPU code."""
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Failed to stat AMD file {source_path}: {exc}") from exc
        if size > _MAX_HOST_ELF_BYTES:
            # The same bound detect() applies. It was a second constant with
            # the same value, which is how two bounds meant to be one drift
            # apart later.
            raise ExtractError(f"AMD file {source_path} is {size} bytes, past the {_MAX_HOST_ELF_BYTES}-byte cap")
        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read AMD file {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"AMD file {source_path} did not fit in memory: {exc}") from exc

        if len(raw) < 20:
            raise ExtractError(f"File too small to be a valid AMD binary: {source_path}")

        if raw[:4] != ELF_MAGIC:
            raise ExtractError(f"Not an ELF file: {source_path}")

        ei_data = raw[5]
        fmt = "<H" if ei_data == ELFDATA2LSB else ">H"
        e_machine = struct.unpack_from(fmt, raw, 18)[0]

        if e_machine == EM_AMDGPU:
            # Standalone AMD code object
            yield from self._extract_code_object(raw, source_path)
        elif e_machine in (EM_X86_64, EM_AARCH64):
            # Host ELF - look for embedded AMD code objects
            yield from self._extract_from_host_elf(raw, source_path)

    # ------------------------------------------------------------------
    # Extraction implementations
    # ------------------------------------------------------------------

    def _extract_code_object(self, raw: bytes, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Extract a standalone AMD code object."""
        gfx_target, metadata = describe_code_object(raw, source_path.name)

        yield GPUCodeBlob.from_bytes(
            raw,
            vendor="amd",
            target_arch=gfx_target,
            container_format="amdgpu_co",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method="amd_offload",
            container_metadata=metadata,
        )

    def _extract_from_host_elf(self, raw: bytes, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Extract embedded AMD code objects from a host ELF."""
        try:
            hdr = _elf.parse_elf_header(raw)
        except (ExtractError, struct.error, IndexError):
            logger.debug("Failed to parse host ELF header for AMD extraction")
            return

        if "e_shoff" not in hdr:
            return

        try:
            sections = _elf.parse_section_headers(raw, hdr)
        except (ExtractError, struct.error, IndexError):
            logger.debug("Failed to parse host ELF section headers")
            return

        if not sections:
            return

        _elf.resolve_section_names(raw, sections, hdr.get("e_shstrndx", 0))

        # Find HIP fat binary sections
        budget = Budget(len(raw), what=f"AMD host ELF {source_path.name}")
        blob_index = 0
        for sec in sections:
            sec_name = sec.get("name", "")
            if sec_name not in HIP_FATBIN_SECTIONS:
                continue

            sec_data = raw[sec["sh_offset"] : sec["sh_offset"] + sec["sh_size"]]
            if len(sec_data) < 4:
                continue

            if CLANG_OFFLOAD_MAGIC in sec_data[:_BUNDLE_MAGIC_SEARCH_BYTES]:
                # host_elf owns this one. A .hip_fatbin holds a
                # __CLANG_OFFLOAD_BUNDLE__, which is a directory: every entry's
                # offset, size and target triple are written down. host_elf
                # reads that directory; the scan below looks for a four-byte
                # ELF magic and infers each object's extent from its own
                # section table, falling back to a flat 4 KiB when there is
                # none. Two plugins carving the same section produced every
                # AMD blob in a real ROCm host binary twice, with disjoint
                # metadata, so a consumer deduplicating by blob_id kept
                # whichever copy it saw first and silently lost the other.
                # The structural reader wins; what this path knew that it did
                # not -- e_flags, the HSA note, kernel symbols -- reaches it
                # through describe_code_object() instead.
                logger.debug(
                    "amd_offload: {} section {!r} holds a clang offload bundle; host_elf owns it",
                    source_path.name,
                    sec_name,
                )
                continue

            # The fat binary section contains one or more AMD code objects.
            # Jump between ELF magics with find() rather than stepping a byte
            # at a time: the old scan called _extract_elf_from_offset at every
            # hit, and that sliced data[offset:] -- a fresh copy of the whole
            # remaining section each time. A 4 MiB section of dense magics took
            # 127 s to walk.
            offset = 0
            limit = len(sec_data) - 4
            candidates = 0
            while offset < limit:
                hit = sec_data.find(ELF_MAGIC, offset)
                if hit < 0 or hit >= limit:
                    break
                candidates += 1
                if candidates > _MAX_EMBEDDED_ELF_CANDIDATES:
                    logger.warning(
                        "amd_offload: {} section {!r} holds more than {} ELF-magic " "candidates; stopping the scan",
                        source_path.name,
                        sec_name,
                        _MAX_EMBEDDED_ELF_CANDIDATES,
                    )
                    break
                offset = hit
                # Measure the candidate and check its machine type in place.
                # Carving the bytes out first meant copying the whole rest of
                # the section for every stray ELF magic, since an implausible
                # section table clamps the computed extent to "everything
                # left". Only a confirmed AMDGPU object is ever sliced.
                co_len = self._embedded_elf_length(sec_data, offset)
                if co_len is not None and co_len >= 20:
                    ei_data = sec_data[offset + 5]
                    co_endian = "<" if ei_data == ELFDATA2LSB else ">"
                    try:
                        co_machine = u16(sec_data, offset + 18, co_endian, "embedded ELF e_machine")
                    except ExtractError:
                        offset += 4
                        continue

                    if co_machine == EM_AMDGPU:
                        co_data = sec_data[offset : offset + co_len]
                        gfx_target, metadata = describe_code_object(co_data, f"{source_path.name}:{sec_name}+{offset}")
                        metadata["host_section"] = sec_name
                        metadata["embedded_offset"] = offset

                        budget.take(len(co_data))
                        yield GPUCodeBlob.from_bytes(
                            co_data,
                            vendor="amd",
                            target_arch=gfx_target,
                            container_format="amdgpu_co",
                            source_artifact=source_path,
                            extraction_path=[
                                source_path.name,
                                sec_name,
                                f"co_{blob_index}",
                            ],
                            extraction_method="amd_offload",
                            container_metadata=metadata,
                        )
                        blob_index += 1
                        offset += co_len
                        continue

                offset += 4

    def _embedded_elf_length(self, data: bytes, offset: int) -> int | None:
        """Return the length of the ELF binary starting at *offset* in *data*.

        Uses the ELF header's section header table to determine the
        full extent of the ELF binary.

        Every field is read in place at ``offset + n``.  The previous version
        began with ``elf_data = data[offset:]``, copying the entire tail of the
        section before reading a single field -- once per embedded-ELF
        candidate, which is what made a section full of ELF magics quadratic.
        """
        avail = len(data) - offset
        if avail < 64:
            return None

        if data[offset : offset + 4] != ELF_MAGIC:
            return None

        ei_class = data[offset + 4]
        ei_data = data[offset + 5]
        endian = "<" if ei_data == ELFDATA2LSB else ">"

        try:
            if ei_class == ELFCLASS64:
                e_shoff = u64(data, offset + 40, endian, "embedded ELF e_shoff")
                e_shentsize = u16(data, offset + 58, endian, "embedded ELF e_shentsize")
                e_shnum = u16(data, offset + 60, endian, "embedded ELF e_shnum")
            else:
                if avail < 52:
                    return None
                e_shoff = u32(data, offset + 32, endian, "embedded ELF e_shoff")
                e_shentsize = u16(data, offset + 46, endian, "embedded ELF e_shentsize")
                e_shnum = u16(data, offset + 48, endian, "embedded ELF e_shnum")
        except ExtractError:
            return None

        if e_shoff == 0 or e_shentsize == 0 or e_shnum == 0:
            # No section headers; try to use a reasonable default size
            return min(avail, 4096)

        # A section header table that starts past the end of what is available
        # is not a table, and nothing can be sized from it.  Checking here also
        # keeps the loop below from being entered at all for such a candidate.
        if e_shoff >= avail:
            return None

        # The ELF extends at least to the end of the section header table
        elf_end = e_shoff + e_shentsize * e_shnum

        # Also check section data extents
        n_sections = min(e_shnum, _MAX_EMBEDDED_SECTIONS)
        if e_shnum > _MAX_EMBEDDED_SECTIONS:
            logger.debug(
                "Embedded ELF at {} claims {} sections; sizing from the first {}",
                offset,
                e_shnum,
                _MAX_EMBEDDED_SECTIONS,
            )
        for i in range(n_sections):
            sh_off_pos = e_shoff + i * e_shentsize
            if sh_off_pos + e_shentsize > avail:
                break
            try:
                if ei_class == ELFCLASS64:
                    sh_offset = u64(data, offset + sh_off_pos + 24, endian, "embedded section offset")
                    sh_size = u64(data, offset + sh_off_pos + 32, endian, "embedded section size")
                else:
                    sh_offset = u32(data, offset + sh_off_pos + 16, endian, "embedded section offset")
                    sh_size = u32(data, offset + sh_off_pos + 20, endian, "embedded section size")
            except ExtractError:
                break
            # An extent that runs past what is actually there is not evidence
            # about how long this ELF is -- it is a lie, and letting it set
            # elf_end hands the candidate the whole rest of the host section.
            # The result was clamped to ``avail`` afterwards, which made the
            # length safe but not right.  Three other readers in this file were
            # hardened against exactly this and this one was missed.
            if sh_offset > avail or sh_size > avail - sh_offset:
                logger.debug(
                    "Embedded ELF at {} section {} claims [{}, +{}) past the {} bytes available; ignoring",
                    offset,
                    i,
                    sh_offset,
                    sh_size,
                    avail,
                )
                continue
            section_end = sh_offset + sh_size
            if section_end > elf_end:
                elf_end = section_end

        return min(elf_end, avail)

    # ------------------------------------------------------------------
    # ELF header parsing helpers
    # ------------------------------------------------------------------

    def _parse_gfx_target(self, data: bytes) -> str:
        """Extract GFX target from ELF flags."""
        return parse_gfx_target(data)

    def _parse_metadata(self, data: bytes) -> dict[str, Any]:
        """Parse ELF sections to extract kernel names and metadata."""
        return parse_code_object_metadata(data)


def parse_code_object_metadata(data: bytes) -> dict[str, Any]:
    """Parse ELF sections to extract kernel names and metadata.

    Looks for:
    - ``.text`` section (kernel code in AMDGPU code objects)
    - Symbol table entries of type FUNC
    - ``.note`` sections (AMDGPU metadata)
    """
    metadata: dict[str, Any] = {}

    try:
        hdr = _elf.parse_elf_header(data)
    except (ExtractError, struct.error, IndexError):
        logger.debug("Failed to parse ELF header for AMD metadata extraction")
        return metadata

    if "e_shoff" not in hdr:
        return metadata

    endian = hdr["endian"]
    ei_class = hdr["ei_class"]

    try:
        sections = _elf.parse_section_headers(data, hdr)
    except (ExtractError, struct.error, IndexError):
        logger.debug("Failed to parse AMD section headers")
        return metadata

    if not sections:
        return metadata

    _elf.resolve_section_names(data, sections, hdr.get("e_shstrndx", 0))

    metadata["e_flags"] = hdr.get("e_flags", 0)

    # Collect section info
    section_info: list[dict[str, Any]] = []
    for sec in sections:
        name = sec.get("name", "")
        section_info.append(
            {
                "name": name,
                "type": sec["sh_type"],
                "offset": sec["sh_offset"],
                "size": sec["sh_size"],
            }
        )
    metadata["sections"] = section_info

    # Parse symbol table for function symbols
    symtab_sec = None
    strtab_sec = None
    for sec in sections:
        if sec["sh_type"] == SHT_SYMTAB:
            symtab_sec = sec
        if sec.get("name", "") == ".strtab" and sec["sh_type"] == SHT_STRTAB:
            strtab_sec = sec

    func_symbols: list[str] = []
    if symtab_sec is not None:
        if strtab_sec is None and symtab_sec["sh_link"] < len(sections):
            strtab_sec = sections[symtab_sec["sh_link"]]

        if strtab_sec is not None:
            try:
                symbols = _elf.parse_symbol_table(data, symtab_sec, strtab_sec, endian, ei_class)
                for sym in symbols:
                    if sym["type"] == STT_FUNC and sym["name"]:
                        func_symbols.append(sym["name"])
            except (ExtractError, struct.error, IndexError):
                logger.debug("Failed to parse AMD symbol table")

    metadata["kernel_names"] = func_symbols

    hsa_meta = extract_hsa_metadata(data, sections)
    if hsa_meta is not None:
        metadata["hsa"] = hsa_meta

    return metadata


def extract_hsa_metadata(data: bytes, sections: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return decoded AMD HSA metadata from an ELF NOTE section.

    AMDGPU code objects carry their kernel metadata (argument layout,
    LDS usage, codename, ISA version, etc.) inside a NOTE section
    whose name is ``"AMDGPU"`` and whose type is
    :data:`NT_AMDGPU_METADATA` (0x20).  The descriptor is a MSGPACK
    blob.  We decode it once here so a caller gets the kernel
    metadata as plain Python data and never has to know msgpack is
    involved.  On any parse failure we return ``None`` and let
    ingest proceed.
    """
    for sec in sections:
        if sec.get("sh_type") != SHT_NOTE:
            continue
        note_bytes = data[sec["sh_offset"] : sec["sh_offset"] + sec["sh_size"]]
        for name, note_type, desc in iter_elf_notes(note_bytes):
            if name == "AMDGPU" and note_type == NT_AMDGPU_METADATA:
                try:
                    import msgpack  # type: ignore[import-untyped]  # no stubs; local import keeps the hot path fast

                    decoded = msgpack.unpackb(desc, raw=False)
                except Exception as exc:
                    logger.debug("Failed to decode AMDGPU MSGPACK metadata: {}", exc)
                    return None
                if isinstance(decoded, dict):
                    return decoded
                return {"_raw": decoded}
    return None
