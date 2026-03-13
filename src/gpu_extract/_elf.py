# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The ELF structure walk, once, for every plugin that needs it.

:mod:`~gpu_extract.plugins.cubin`, :mod:`~gpu_extract.plugins.amd_offload` and
:mod:`~gpu_extract.plugins.ze_binary` each carried a byte-for-byte copy of the
header, section-table, string-table and symbol-table parsers.  Three copies
means a bounds fix lands in one and leaves the same hole open in the other two,
which is how a string table that allocates one dict entry per NUL byte stayed
live in every ELF format at once.

Everything here reads through :mod:`gpu_extract._safe`, so a length taken from
the file is validated before it is used, and a malformed structure raises
:class:`~gpu_extract.exceptions.ExtractError` instead of ``struct.error`` or
``IndexError``.
"""

from __future__ import annotations

import struct
from typing import Any, BinaryIO

from gpu_extract._safe import u8, unpack_at
from gpu_extract.exceptions import ExtractError

__all__ = [
    "ELFCLASS32",
    "ELFCLASS64",
    "ELFDATA2LSB",
    "ELFDATA2MSB",
    "StringTable",
    "MAX_TABLE_BYTES",
    "elf_params",
    "parse_elf_header",
    "parse_section_headers",
    "parse_symbol_table",
    "read_sections_from_file",
    "read_string_table",
    "resolve_section_names",
]

# Caps for the seek-based reader, applied to the bytes actually read rather
# than to the declared size: e_shnum and e_shentsize are both 16-bit, so a
# *declared* table can name 4 GiB while the file holds a few hundred entries.
# Clamping first and capping second means a truncated declaration reads as the
# part that is present, and only a genuinely enormous table is refused.
MAX_TABLE_BYTES = 64 * 1024 * 1024

ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1  # little-endian
ELFDATA2MSB = 2  # big-endian

# Section header layouts, by ELF class.
_SHDR_FMT = {
    ELFCLASS64: "IIQQQQIIQQ",
    ELFCLASS32: "IIIIIIIIII",
}
_SHDR_FIELDS = (
    "sh_name",
    "sh_type",
    "sh_flags",
    "sh_addr",
    "sh_offset",
    "sh_size",
    "sh_link",
    "sh_info",
    "sh_addralign",
    "sh_entsize",
)

# Symbol layouts differ in field *order* between the two classes, not just width.
_SYM_FMT = {
    ELFCLASS64: ("IBBHQQ", ("st_name", "st_info", "st_other", "st_shndx", "st_value", "st_size")),
    ELFCLASS32: ("IIIBBH", ("st_name", "st_value", "st_size", "st_info", "st_other", "st_shndx")),
}


def elf_params(data: bytes) -> tuple[int, str, str]:
    """Return ``(ei_class, endian, endian)`` from the ELF identification bytes."""
    ei_class = u8(data, 4, "ELF ei_class")
    ei_data = u8(data, 5, "ELF ei_data")
    endian = "<" if ei_data == ELFDATA2LSB else ">"
    return ei_class, endian, endian


def parse_elf_header(data: bytes) -> dict[str, Any]:
    """Parse the ELF header into a dict of fields.

    A buffer too short to hold the full header yields just ``ei_class`` and
    ``endian``; callers detect that by the absence of ``e_shoff``.
    """
    ei_class, endian, _ = elf_params(data)

    hdr: dict[str, Any] = {"ei_class": ei_class, "endian": endian}

    if ei_class == ELFCLASS64:
        if len(data) < 64:
            return hdr
        fields = unpack_at(data, 16, f"{endian}HHIQQQIHHHHHH", "ELF64 header")
    else:
        if len(data) < 52:
            return hdr
        fields = unpack_at(data, 16, f"{endian}HHIIIIIHHHHHH", "ELF32 header")

    (
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        _e_phoff,
        e_shoff,
        e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = fields

    hdr.update(
        {
            "e_type": e_type,
            "e_machine": e_machine,
            "e_flags": e_flags,
            "e_shoff": e_shoff,
            "e_shentsize": e_shentsize,
            "e_shnum": e_shnum,
            "e_shstrndx": e_shstrndx,
        }
    )
    return hdr


def _parse_section_table(
    table: bytes,
    ei_class: int,
    endian: str,
    e_shentsize: int,
    count: int,
) -> list[dict[str, Any]]:
    """Walk a section header table already isolated in *table*."""
    fmt = f"{endian}{_SHDR_FMT.get(ei_class, _SHDR_FMT[ELFCLASS32])}"
    entry_size = struct.calcsize(fmt)
    if e_shentsize < entry_size:
        raise ExtractError(
            f"ELF section header table declares e_shentsize={e_shentsize}, "
            f"too small for the {entry_size}-byte layout of this ELF class"
        )

    sections: list[dict[str, Any]] = []
    for i in range(count):
        offset = i * e_shentsize
        if offset + e_shentsize > len(table):
            break
        values = unpack_at(table, offset, fmt, f"ELF section header {i}")
        sections.append(dict(zip(_SHDR_FIELDS, values, strict=True)))
    return sections


def parse_section_headers(data: bytes, hdr: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse every section header described by *hdr*.

    Stops early at the first entry that does not fit in *data*, matching what
    a truncated-but-otherwise-sane object file deserves.  A declared
    ``e_shentsize`` smaller than the layout it claims to hold is a different
    matter -- that is the field that made the old bounds check pass while the
    read itself ran off the end -- and is rejected outright.
    """
    e_shoff = hdr.get("e_shoff", 0)
    e_shentsize = hdr.get("e_shentsize", 0)
    e_shnum = hdr.get("e_shnum", 0)

    if e_shoff == 0 or e_shentsize == 0 or e_shnum == 0:
        return []

    # Slicing clamps, so a table running past the end simply yields the part
    # that is present and the walk stops there.
    table = data[e_shoff : e_shoff + e_shnum * e_shentsize]
    return _parse_section_table(table, hdr["ei_class"], hdr["endian"], e_shentsize, e_shnum)


def read_sections_from_file(
    fh: BinaryIO,
    file_size: int,
    *,
    max_table_bytes: int = MAX_TABLE_BYTES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read an ELF's header and named section table by seeking.

    ``detect()`` is documented as a cheap sniff over ``content_head``, but the
    section table can sit anywhere in the file, so the plugins that needed it
    reached for ``read_bytes()`` -- and a 3 GiB sparse ELF then raised
    ``MemoryError`` out of detection.  This touches the 64-byte header, the
    section table, and the section-name string table, and nothing else.

    Returns ``(hdr, sections)`` with each section's ``name`` already resolved.

    Truncation is clamped, exactly as :func:`parse_section_headers` clamps it.
    That is not a detail: this function feeds ``detect()`` and the in-memory
    one feeds ``extract()``, so a table declared past the end of the file used
    to yield no sections here and every section that *was* present there. The
    two halves of one plugin then disagreed about the same file -- ``detect``
    said "no GPU code", ``extract`` on the same bytes found a ``.hip_fatbin``
    -- and which answer a caller got depended on which half it called.
    """
    fh.seek(0)
    head = fh.read(64)
    hdr = parse_elf_header(head)
    if "e_shoff" not in hdr:
        return hdr, []

    e_shoff = hdr["e_shoff"]
    e_shentsize = hdr["e_shentsize"]
    e_shnum = hdr["e_shnum"]
    if e_shoff == 0 or e_shentsize == 0 or e_shnum == 0:
        return hdr, []
    if e_shoff < 0 or e_shoff >= file_size:
        return hdr, []

    # Read what the file actually holds rather than what it claims, then walk
    # the entries that fit.  ``parse_section_headers`` gets the same list from
    # the same bytes because slicing clamps the same way.
    table_bytes = min(e_shnum * e_shentsize, file_size - e_shoff)
    if table_bytes > max_table_bytes:
        raise ExtractError(f"ELF section table of {table_bytes} bytes is past the {max_table_bytes}-byte cap")

    fh.seek(e_shoff)
    table = fh.read(table_bytes)
    sections = _parse_section_table(table, hdr["ei_class"], hdr["endian"], e_shentsize, e_shnum)

    shstrndx = hdr.get("e_shstrndx", 0)
    if shstrndx < 0 or shstrndx >= len(sections):
        for sec in sections:
            sec["name"] = ""
        return hdr, sections

    shstrtab = sections[shstrndx]
    off, size = shstrtab["sh_offset"], shstrtab["sh_size"]
    if size > max_table_bytes or off < 0 or size < 0 or off + size > file_size:
        strings = StringTable(b"")
    else:
        fh.seek(off)
        strings = StringTable(fh.read(size))
    for sec in sections:
        sec["name"] = strings.get(sec["sh_name"], "")
    return hdr, sections


class StringTable:
    """An ELF string table, resolved one name at a time.

    The eager version of this built ``{offset: name}`` for the whole section
    before any caller asked for anything -- one dict entry per NUL byte, so a
    16 MiB table of NULs cost 16 million entries and about 1.4 GiB resident.
    Resolving on demand touches only the bytes a lookup actually needs, and
    answers exactly what the map did.
    """

    __slots__ = ("_buf",)

    def __init__(self, buf: bytes) -> None:
        self._buf = buf

    def get(self, offset: int, default: str = "") -> str:
        """Return the string starting at *offset*, or *default*.

        Only a genuine string start resolves -- index 0, or the byte after a
        NUL.  An offset pointing into the middle of a string has no answer,
        which is precisely the behaviour of the dict this replaces, and is
        what every ELF plugin now agrees on.
        """
        buf = self._buf
        if offset < 0 or offset >= len(buf):
            return default
        if offset and buf[offset - 1] != 0:
            return default
        return self._read_from(offset)

    def _read_from(self, offset: int) -> str:
        end = self._buf.find(b"\x00", offset)
        if end < 0:
            end = len(self._buf)
        return self._buf[offset:end].decode("ascii", errors="replace")

    def __len__(self) -> int:
        return len(self._buf)


def read_string_table(data: bytes, offset: int, size: int) -> StringTable:
    """Return the string table at ``[offset, offset + size)``.

    A table that does not fit in *data* yields an empty one rather than an
    error: a missing name is not a reason to abandon an otherwise readable
    object file.
    """
    if offset < 0 or size < 0 or offset + size > len(data):
        return StringTable(b"")
    return StringTable(data[offset : offset + size])


def resolve_section_names(data: bytes, sections: list[dict[str, Any]], shstrndx: int) -> None:
    """Fill in each section's ``name`` from the section-name string table."""
    if shstrndx < 0 or shstrndx >= len(sections):
        for sec in sections:
            sec["name"] = ""
        return

    shstrtab_sec = sections[shstrndx]
    strings = read_string_table(data, shstrtab_sec["sh_offset"], shstrtab_sec["sh_size"])

    for sec in sections:
        sec["name"] = strings.get(sec["sh_name"], "")


def parse_symbol_table(
    data: bytes,
    symtab_sec: dict[str, Any],
    strtab_sec: dict[str, Any],
    endian: str,
    ei_class: int,
) -> list[dict[str, Any]]:
    """Parse a symbol table section into a list of symbol dicts."""
    sym_offset = symtab_sec["sh_offset"]
    sym_size = symtab_sec["sh_size"]
    sym_entsize = symtab_sec["sh_entsize"]

    if sym_entsize == 0:
        return []

    strtab = read_string_table(data, strtab_sec["sh_offset"], strtab_sec["sh_size"])

    fmt_body, names = _SYM_FMT.get(ei_class, _SYM_FMT[ELFCLASS32])
    fmt = f"{endian}{fmt_body}"
    entry_size = struct.calcsize(fmt)
    if sym_entsize < entry_size:
        raise ExtractError(
            f"ELF symbol table declares sh_entsize={sym_entsize}, " f"too small for the {entry_size}-byte symbol layout"
        )

    # A declared sh_size may name far more symbols than the file can hold; the
    # loop below would walk off the end and stop, but only after building one
    # dict per phantom entry.  Clamp to what actually fits up front -- the
    # result is the same list, without the intervening allocations.
    room = max(0, len(data) - sym_offset) // sym_entsize
    count = min(sym_size // sym_entsize, room)

    symbols: list[dict[str, Any]] = []
    for i in range(count):
        off = sym_offset + i * sym_entsize
        values = dict(zip(names, unpack_at(data, off, fmt, f"ELF symbol {i}"), strict=True))
        st_info = values["st_info"]
        symbols.append(
            {
                "name": strtab.get(values["st_name"], ""),
                "value": values["st_value"],
                "size": values["st_size"],
                "type": st_info & 0xF,
                "bind": (st_info >> 4) & 0xF,
                "shndx": values["st_shndx"],
            }
        )

    return symbols
