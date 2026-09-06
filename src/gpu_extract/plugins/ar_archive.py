# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for ``ar`` archives (``.a``) holding GPU code.

A static archive is an ``ar`` file whose members are ordinary relocatable ELF
objects, each carrying ``.nv_fatbin`` sections just as a shared object does --
so the GPU code is there, in the same shapes, and was simply never opened.

Members are read one at a time straight out of the file rather than by
loading the archive, so memory use follows the size of one member rather
than the size of the archive.

The ELF walk itself is not reimplemented here.  A member is an ELF image, and
:class:`~gpu_extract.plugins.host_elf.HostElfIngestPlugin` already owns the
rule for finding GPU sections inside one -- the same rule ``pe_host`` and
``macho_host`` share.  This plugin finds the members and hands each over.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from loguru import logger

from gpu_extract._safe import MAX_BLOBS_PER_ARTIFACT, Budget
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.host_elf import HostElfIngestPlugin
from gpu_extract.types import GPUCodeBlob

AR_MAGIC = b"!<arch>\n"

# Every member is preceded by a fixed 60-byte header:
#   name[16] mtime[12] uid[6] gid[6] mode[8] size[10] magic[2]
_AR_HEADER_SIZE = 60
_AR_HEADER_MAGIC = b"\x60\x0a"

ELF_MAGIC = b"\x7fELF"

# An archive past this size is not something to walk from a four-byte magic.
_MAX_ARCHIVE_BYTES = 8 * 1024 * 1024 * 1024

# One member of a static archive is a relocatable object; the cap stops a crafted header
# from asking for a gigabyte-long "object".
_MAX_MEMBER_BYTES = 512 * 1024 * 1024

# Members whose declared size exceeds this are not read even though they are
# under the member cap, unless they start with an ELF magic -- checked by
# reading four bytes first, so a huge non-ELF member costs four bytes.
_ELF_SNIFF_BYTES = 4

# A runaway guard, not a real limit.
_MAX_MEMBERS = 500_000

# Members that are archive bookkeeping rather than objects.
_SPECIAL_MEMBERS = frozenset({"/", "//", "/SYM64/", "__.SYMDEF", "__.SYMDEF SORTED", "ARFILENAMES/"})


class ArArchiveIngestPlugin:
    """Ingest plugin for ``ar`` static archives containing GPU code."""

    name = "ar_archive"
    supported_extensions: list[str] = [".a", ".lib"]
    supported_magic_bytes: list[bytes] = [AR_MAGIC]

    def __init__(self) -> None:
        self._host_elf = HostElfIngestPlugin()

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """An archive is identified by its magic, not by its name.

        ``.lib`` is in ``supported_extensions`` because MSVC import libraries
        use it, but the extension is only ever a hint: a ``.a`` that is not an
        archive is refused here, and an archive under any other name is still
        found.
        """
        return content_head[: len(AR_MAGIC)] == AR_MAGIC

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Yield every GPU blob in every ELF member of the archive."""
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Failed to stat archive {source_path}: {exc}") from exc
        if size > _MAX_ARCHIVE_BYTES:
            raise ExtractError(f"Archive {source_path} is {size} bytes, past the {_MAX_ARCHIVE_BYTES}-byte cap")

        budget = Budget(
            size,
            what=f"ar archive {source_path.name}",
            max_blobs=MAX_BLOBS_PER_ARTIFACT,
        )

        try:
            with source_path.open("rb") as handle:
                if handle.read(len(AR_MAGIC)) != AR_MAGIC:
                    logger.warning("ar_archive: {} does not carry the ar magic", source_path)
                    return
                long_names = b""
                members = 0
                for name, offset, member_size in self._iter_members(handle, size, source_path):
                    members += 1
                    if members > _MAX_MEMBERS:
                        logger.warning(
                            "ar_archive: {} declares more than {} members; stopping",
                            source_path,
                            _MAX_MEMBERS,
                        )
                        return

                    # The GNU long-name table is a member, and it has to be
                    # read before the names that point into it can be resolved.
                    # It always precedes them.
                    if name == "//":
                        handle.seek(offset)
                        long_names = handle.read(min(member_size, _MAX_MEMBER_BYTES))
                        continue
                    if name in _SPECIAL_MEMBERS:
                        continue

                    resolved = self._resolve_name(name, long_names)
                    yield from self._member_blobs(
                        handle,
                        offset,
                        member_size,
                        member_name=resolved,
                        source_path=source_path,
                        budget=budget,
                    )
        except OSError as exc:
            raise ExtractError(f"Failed to read archive {source_path}: {exc}") from exc

    # ------------------------------------------------------------------
    # Member walking
    # ------------------------------------------------------------------

    def _iter_members(self, handle: BinaryIO, size: int, source_path: Path) -> Iterator[tuple[str, int, int]]:
        """Yield ``(raw_name, data_offset, data_size)`` for each member.

        Member data is padded to an even offset, and the pad byte is not part
        of the member -- reading the size without re-aligning walks the header
        of the next member off by one and loses the rest of the archive.
        """
        pos = len(AR_MAGIC)
        while pos + _AR_HEADER_SIZE <= size:
            handle.seek(pos)
            header = handle.read(_AR_HEADER_SIZE)
            if len(header) < _AR_HEADER_SIZE:
                return
            if header[58:60] != _AR_HEADER_MAGIC:
                logger.debug(
                    "ar_archive: {} member header at {} lacks its terminator; stopping",
                    source_path,
                    pos,
                )
                return
            raw_name = header[:16].decode("ascii", "replace").rstrip()
            try:
                member_size = int(header[48:58].decode("ascii", "replace").strip() or "0")
            except ValueError:
                logger.debug(
                    "ar_archive: {} member at {} has an unparseable size; stopping",
                    source_path,
                    pos,
                )
                return
            if member_size < 0:
                return

            data_offset = pos + _AR_HEADER_SIZE
            if data_offset + member_size > size:
                logger.warning(
                    "ar_archive: {} member {!r} declares {} bytes past the end of the file; stopping",
                    source_path,
                    raw_name,
                    member_size,
                )
                return

            # BSD archives store long names in the first bytes of the member
            # data as ``#1/<len>``; the name is then part of what the size
            # covers, so both the offset and the size have to move.
            name = raw_name
            if raw_name.startswith("#1/"):
                try:
                    name_len = int(raw_name[3:])
                except ValueError:
                    name_len = 0
                if 0 < name_len <= member_size:
                    handle.seek(data_offset)
                    name = handle.read(name_len).decode("ascii", "replace").rstrip("\x00")
                    data_offset += name_len
                    member_size -= name_len

            yield name, data_offset, member_size

            advance = _AR_HEADER_SIZE + member_size
            if raw_name.startswith("#1/"):
                # data_offset/member_size were already adjusted above; the
                # stride is still measured from the header.
                advance = data_offset + member_size - pos
            step = advance + (advance % 2)
            if step <= 0:
                return
            pos += step

    def _resolve_name(self, name: str, long_names: bytes) -> str:
        """Resolve a GNU ``/<offset>`` name against the ``//`` table."""
        if not name.startswith("/") or name == "/":
            return name.rstrip("/")
        try:
            offset = int(name[1:])
        except ValueError:
            return name.rstrip("/")
        if not 0 <= offset < len(long_names):
            return name
        end = long_names.find(b"/\n", offset)
        if end == -1:
            end = long_names.find(b"\x00", offset)
        if end == -1:
            end = len(long_names)
        return long_names[offset:end].decode("ascii", "replace")

    def _member_blobs(
        self,
        handle: BinaryIO,
        offset: int,
        member_size: int,
        *,
        member_name: str,
        source_path: Path,
        budget: Budget,
    ) -> Iterator[GPUCodeBlob]:
        """Yield the GPU blobs in one archive member, if it is an ELF."""
        if member_size < 64:
            return
        handle.seek(offset)
        if handle.read(_ELF_SNIFF_BYTES) != ELF_MAGIC:
            # Not an object this plugin has anything to say about. Costs four
            # bytes rather than the member.
            return
        if member_size > _MAX_MEMBER_BYTES:
            logger.warning(
                "ar_archive: {} member {!r} is {} bytes, past the {}-byte member cap; skipping",
                source_path,
                member_name,
                member_size,
                _MAX_MEMBER_BYTES,
            )
            return

        handle.seek(offset)
        try:
            data = handle.read(member_size)
        except MemoryError:
            logger.warning(
                "ar_archive: {} member {!r} did not fit in memory; skipping",
                source_path,
                member_name,
            )
            return
        if len(data) != member_size:
            logger.warning(
                "ar_archive: {} member {!r} is short ({} of {} bytes); skipping",
                source_path,
                member_name,
                len(data),
                member_size,
            )
            return

        yield from self._host_elf.extract_from_bytes(
            data,
            source_path=source_path,
            extraction_prefix_head=(member_name,),
            budget=budget,
            producer=self.name,
        )
