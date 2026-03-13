# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A host image's section headers are numbers the input chose.

``macho_host`` and ``pe_host`` each read a section's ``offset`` and ``size``
straight out of the file and sliced the file with them. A slice is forgiving in
exactly the wrong way, so both plugins could be made to emit bytes that are not
the named section's contents:

* a Mach-O ``__compute`` section declaring ``[0, filesize)`` yielded the whole
  host image -- header, load commands, CPU code -- as one blob labelled
  ``vendor=apple container_format=macho_metallib``;
* the same section declaring ``size = 0xFFFFF000`` yielded a blob silently
  truncated to the file's length, with nothing logged at any level;
* a PE section header with ``SizeOfRawData = 0xFFFFF000`` did the same;
* several section headers aimed at one region turned one file into a multiple
  of itself, and one section reaching over its neighbour emitted the
  neighbour's bytes under its own name.

Every test below pins one of those and fails against the code as it was. The
inputs are all a few kilobytes, well under ``OUTPUT_SIZE_FLOOR``, so the
:class:`~gpu_extract._safe.Budget` ceiling cannot be what refuses them --
``test_the_output_budget_is_not_what_refuses_these`` asserts that outright, so
these cannot quietly degrade into tests of a different mechanism.
"""

from __future__ import annotations

import io
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from loguru import logger

from gpu_extract._safe import Budget
from gpu_extract.exceptions import UnsupportedFormatError
from gpu_extract.plugins.macho_host import MachoHostIngestPlugin

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DYLIB = FIXTURES / "macho" / "minimal_with_fatbin.dylib"
DLL = FIXTURES / "pe" / "minimal_with_fatbin.dll"
FATBIN = FIXTURES / "cubins" / "saxpy.fatbin"


class _Warnings:
    """Collect WARNING-level log lines emitted inside the block."""

    def __init__(self) -> None:
        self.buf = io.StringIO()
        self._sink: int | None = None

    def __enter__(self) -> _Warnings:
        self._sink = logger.add(self.buf, level="WARNING", format="{message}")
        return self

    def __exit__(self, *exc: object) -> None:
        if self._sink is not None:
            logger.remove(self._sink)

    @property
    def text(self) -> str:
        return self.buf.getvalue()


# ---------------------------------------------------------------------------
# Mach-O images, built from the mach-o/loader.h field table
# ---------------------------------------------------------------------------
#
# Deliberately not built with the parser's ``struct`` format strings. The
# committed fixture builder uses strings character-identical to the parser's,
# so it can only show the two agree; if both named the same wrong layout the
# test would still pass. Here every field is written at its documented byte
# offset instead, so the layout is asserted against the ABI rather than against
# the code under test.

MH_MAGIC_64 = 0xFEEDFACF
LC_SEGMENT_64 = 0x19
MACH_HEADER_64_SIZE = 32
SEGMENT_COMMAND_64_SIZE = 72
SECTION_64_SIZE = 80


def _le(value: int, width: int) -> bytes:
    return int(value).to_bytes(width, "little")


def _name16(name: bytes) -> bytes:
    assert len(name) <= 16
    return name.ljust(16, b"\x00")


def macho64(sections: list[dict], *, payload: bytes = b"", payload_at: int | None = None) -> bytes:
    """A thin 64-bit little-endian Mach-O with one ``LC_SEGMENT_64``.

    *sections* is a list of ``{"sectname", "offset", "size"}`` dicts, written
    verbatim into the section records so a test can declare an extent the file
    does not have.
    """
    nsects = len(sections)
    cmdsize = SEGMENT_COMMAND_64_SIZE + nsects * SECTION_64_SIZE

    hdr = bytearray(MACH_HEADER_64_SIZE)
    hdr[0:4] = _le(MH_MAGIC_64, 4)  # magic
    hdr[4:8] = _le(0x01000007, 4)  # cputype  CPU_TYPE_X86_64
    hdr[8:12] = _le(3, 4)  # cpusubtype
    hdr[12:16] = _le(6, 4)  # filetype MH_DYLIB
    hdr[16:20] = _le(1, 4)  # ncmds
    hdr[20:24] = _le(cmdsize, 4)  # sizeofcmds
    hdr[24:28] = _le(1, 4)  # flags
    hdr[28:32] = _le(0, 4)  # reserved

    seg = bytearray(SEGMENT_COMMAND_64_SIZE)
    seg[0:4] = _le(LC_SEGMENT_64, 4)  # cmd
    seg[4:8] = _le(cmdsize, 4)  # cmdsize
    seg[8:24] = _name16(b"__DATA")  # segname
    seg[24:32] = _le(0, 8)  # vmaddr
    seg[32:40] = _le(0, 8)  # vmsize
    seg[40:48] = _le(0, 8)  # fileoff
    seg[48:56] = _le(0, 8)  # filesize
    seg[56:60] = _le(7, 4)  # maxprot
    seg[60:64] = _le(3, 4)  # initprot
    seg[64:68] = _le(nsects, 4)  # nsects
    seg[68:72] = _le(0, 4)  # flags

    recs = bytearray()
    for sec in sections:
        rec = bytearray(SECTION_64_SIZE)
        rec[0:16] = _name16(sec["sectname"])  # sectname
        rec[16:32] = _name16(b"__DATA")  # segname
        rec[32:40] = _le(0, 8)  # addr
        rec[40:48] = _le(sec["size"], 8)  # size
        rec[48:52] = _le(sec["offset"], 4)  # offset
        recs += rec  # align/reloff/nreloc/flags/reserved1-3 stay zero

    out = bytearray(bytes(hdr) + bytes(seg) + bytes(recs))
    if payload:
        at = len(out) if payload_at is None else payload_at
        out += b"\x00" * max(0, at - len(out))
        out[at : at + len(payload)] = payload
    return bytes(out)


def _load_commands_end(nsects: int) -> int:
    """First file offset a section of such an image may legally occupy."""
    return MACH_HEADER_64_SIZE + SEGMENT_COMMAND_64_SIZE + nsects * SECTION_64_SIZE


def decode_macho64_sections(raw: bytes) -> list[tuple[str, int, int]]:
    """Read a thin 64-bit Mach-O's section table straight from the ABI.

    Independent of :mod:`gpu_extract.plugins.macho_host`: no shared format
    string, no shared constant, every field at the offset ``mach-o/loader.h``
    documents. Used to check the committed fixture against the specification
    rather than against the parser that reads it.
    """
    assert int.from_bytes(raw[0:4], "little") == MH_MAGIC_64
    ncmds = int.from_bytes(raw[16:20], "little")
    out: list[tuple[str, int, int]] = []
    pos = MACH_HEADER_64_SIZE
    for _ in range(ncmds):
        cmd = int.from_bytes(raw[pos : pos + 4], "little")
        cmdsize = int.from_bytes(raw[pos + 4 : pos + 8], "little")
        if cmd == LC_SEGMENT_64:
            nsects = int.from_bytes(raw[pos + 64 : pos + 68], "little")
            table = pos + SEGMENT_COMMAND_64_SIZE
            for idx in range(nsects):
                rec = table + idx * SECTION_64_SIZE
                name = raw[rec : rec + 16].rstrip(b"\x00").decode("ascii")
                size = int.from_bytes(raw[rec + 40 : rec + 48], "little")
                offset = int.from_bytes(raw[rec + 48 : rec + 52], "little")
                out.append((name, offset, size))
        if cmdsize == 0:
            break
        pos += cmdsize
    return out


# ---------------------------------------------------------------------------
# PE images
# ---------------------------------------------------------------------------

_PE_OPT_HEADER_SIZE = 0xF0
_PE_FILE_ALIGNMENT = 0x200


def pe64(sections: list[dict]) -> bytes:
    """A PE32+ DLL with one section header per entry of *sections*.

    Each entry is ``{"name", "data"}`` plus optional ``"offset"`` / ``"size"``
    overrides written verbatim into ``PointerToRawData`` / ``SizeOfRawData``.
    ``pe_host`` parses PE with third-party ``pefile``, so a builder written
    here cannot make the parser agree with itself the way a hand-rolled Mach-O
    builder can.
    """
    e_lfanew = 64
    dos = bytearray(64)
    dos[0:2] = b"MZ"
    dos[0x3C:0x40] = struct.pack("<I", e_lfanew)

    coff = struct.pack("<HHIIIHH", 0x8664, len(sections), 0, 0, 0, _PE_OPT_HEADER_SIZE, 0x2022)
    optional = (
        struct.pack("<HBBIIIII", 0x20B, 14, 0, 0, 0, 0, 0, 0)
        + struct.pack(
            "<QIIHHHHHHIIIIHHQQQQII",
            0x10000000,
            0x1000,
            _PE_FILE_ALIGNMENT,
            6,
            0,
            0,
            0,
            6,
            0,
            0,
            0x2000,
            _PE_FILE_ALIGNMENT,
            0,
            2,
            0,
            0x100000,
            0x1000,
            0x100000,
            0x1000,
            0,
            16,
        )
        + b"\x00" * (16 * 8)
    )
    assert len(optional) == _PE_OPT_HEADER_SIZE

    headers_end = e_lfanew + 4 + len(coff) + _PE_OPT_HEADER_SIZE + 40 * len(sections)
    cursor = ((headers_end + _PE_FILE_ALIGNMENT - 1) // _PE_FILE_ALIGNMENT) * _PE_FILE_ALIGNMENT

    table = b""
    body: list[tuple[int, bytes]] = []
    for idx, sec in enumerate(sections):
        data = sec["data"]
        raw_size = ((len(data) + _PE_FILE_ALIGNMENT - 1) // _PE_FILE_ALIGNMENT) * _PE_FILE_ALIGNMENT
        body.append((cursor, data))
        table += struct.pack(
            "<8sIIIIIIHHI",
            sec["name"].ljust(8, b"\x00"),
            len(data),  # VirtualSize
            0x1000 * (idx + 1),  # VirtualAddress
            sec.get("size", raw_size),  # SizeOfRawData
            sec.get("offset", cursor),  # PointerToRawData
            0,
            0,
            0,
            0,
            0x40000040,
        )
        cursor += raw_size

    out = bytearray(cursor)
    out[0:64] = dos
    out[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
    out[e_lfanew + 4 : e_lfanew + 4 + len(coff)] = coff
    start = e_lfanew + 4 + len(coff)
    out[start : start + _PE_OPT_HEADER_SIZE] = optional
    start += _PE_OPT_HEADER_SIZE
    out[start : start + len(table)] = table
    for offset, data in body:
        out[offset : offset + len(data)] = data
    return bytes(out)


def pe_plugin():
    pytest.importorskip("pefile")
    from gpu_extract.plugins.pe_host import PeHostIngestPlugin

    return PeHostIngestPlugin()


def mutate_pe_section_field(raw: bytes, *, field_offset: int, value: int, section: int = 0) -> bytes:
    """Rewrite one uint32 of section header *section* of a PE."""
    e_lfanew = int.from_bytes(raw[0x3C:0x40], "little")
    opt_size = int.from_bytes(raw[e_lfanew + 20 : e_lfanew + 22], "little")
    table = e_lfanew + 24 + opt_size
    out = bytearray(raw)
    struct.pack_into("<I", out, table + 40 * section + field_offset, value)
    return bytes(out)


_SIZE_OF_RAW_DATA = 16
_POINTER_TO_RAW_DATA = 20


# ---------------------------------------------------------------------------
# 1. A section may not be the whole image
# ---------------------------------------------------------------------------


class TestSectionExtentsMustFitTheImage:
    def test_macho_section_spanning_the_whole_file_is_not_emitted_as_gpu_code(self, tmp_path: Path) -> None:
        """``__compute`` at ``[0, filesize)`` used to hand back the host image.

        The blob's ``raw_bytes`` was the file, magic and load commands
        included, reported as ``vendor=apple``.
        """
        host = b"HOSTSECRET" * 256
        probe = macho64([{"sectname": b"__compute", "offset": 0, "size": 0}], payload=host)
        image = macho64([{"sectname": b"__compute", "offset": 0, "size": len(probe)}], payload=host)
        assert len(image) == len(probe)
        path = tmp_path / "whole_image.dylib"
        path.write_bytes(image)

        plugin = MachoHostIngestPlugin()
        with _Warnings() as caught:
            blobs = list(plugin.extract(path))
        assert blobs == []
        assert not any(b.raw_bytes.startswith(b"\xcf\xfa\xed\xfe") for b in blobs)
        assert "__compute" in caught.text and "load commands" in caught.text
        assert plugin.detect(path, image[:1024]) is False

    def test_macho_four_gigabyte_section_is_refused_rather_than_truncated(self, tmp_path: Path) -> None:
        """``size = 0xFFFFF000`` used to yield the file's tail with no warning.

        Both halves matter: no blob, and a diagnostic. The silent truncation
        was the part that made a hostile image indistinguishable from a real
        one in a log.
        """
        payload = b"\xde\xad\xbe\xef" * 64
        start = _load_commands_end(1)
        image = macho64(
            [{"sectname": b"__compute", "offset": start, "size": 0xFFFFF000}],
            payload=payload,
            payload_at=start,
        )
        path = tmp_path / "four_gig.dylib"
        path.write_bytes(image)

        plugin = MachoHostIngestPlugin()
        with _Warnings() as caught:
            blobs = list(plugin.extract(path))
        assert blobs == []
        assert str(start + 0xFFFFF000) in caught.text  # the declared end, named in full
        assert "does not fit" in caught.text

    def test_pe_four_gigabyte_section_is_refused_rather_than_truncated(self, tmp_path: Path) -> None:
        """The committed DLL with ``SizeOfRawData`` set to 4 GiB.

        It used to yield a blob and log nothing at any level.
        """
        plugin = pe_plugin()
        image = mutate_pe_section_field(DLL.read_bytes(), field_offset=_SIZE_OF_RAW_DATA, value=0xFFFFF000)
        path = tmp_path / "four_gig.dll"
        path.write_bytes(image)

        with _Warnings() as caught:
            blobs = list(plugin.extract(path))
        assert blobs == []
        assert "does not fit" in caught.text
        assert str(512 + 0xFFFFF000) in caught.text  # the declared end, named in full
        assert plugin.detect(path, image[:1024]) is False

    def test_pe_section_covering_the_headers_is_refused(self, tmp_path: Path) -> None:
        """``PointerToRawData = 0`` for the length of the file."""
        plugin = pe_plugin()
        raw = DLL.read_bytes()
        image = mutate_pe_section_field(raw, field_offset=_SIZE_OF_RAW_DATA, value=len(raw))
        image = mutate_pe_section_field(image, field_offset=_POINTER_TO_RAW_DATA, value=0)
        path = tmp_path / "whole_image.dll"
        path.write_bytes(image)

        with _Warnings() as caught:
            blobs = list(plugin.extract(path))
        assert blobs == []
        assert "section table" in caught.text

    def test_pe_section_pointing_past_the_end_of_the_file_says_so(self, tmp_path: Path) -> None:
        """It yielded nothing before too -- but silently, which reads as
        "this file holds no GPU code" rather than "this file is malformed"."""
        plugin = pe_plugin()
        raw = DLL.read_bytes()
        image = mutate_pe_section_field(raw, field_offset=_POINTER_TO_RAW_DATA, value=len(raw) + 0x10000)
        path = tmp_path / "past_eof.dll"
        path.write_bytes(image)

        with _Warnings() as caught:
            assert list(plugin.extract(path)) == []
        assert "does not fit" in caught.text


# ---------------------------------------------------------------------------
# 2. Two section headers may not claim the same bytes
# ---------------------------------------------------------------------------


class TestSectionsMayNotOverlap:
    N_SECTIONS = 8

    def _tiled_macho(self) -> tuple[bytes, int]:
        """One region, claimed by *N_SECTIONS* ``__compute`` headers."""
        start = _load_commands_end(self.N_SECTIONS)
        agx = b"\xaa" * 512
        secs = [{"sectname": b"__compute", "offset": start, "size": len(agx)} for _ in range(self.N_SECTIONS)]
        return macho64(secs, payload=agx, payload_at=start), len(agx)

    def test_macho_sections_claiming_one_region_do_not_multiply_it(self, tmp_path: Path) -> None:
        """Eight headers over one 512-byte region emitted eight blobs."""
        image, region = self._tiled_macho()
        path = tmp_path / "tiled.dylib"
        path.write_bytes(image)

        with _Warnings() as caught:
            blobs = list(MachoHostIngestPlugin().extract(path))
        assert blobs == []
        assert sum(len(b.raw_bytes) for b in blobs) <= len(image)
        assert "also claims" in caught.text
        assert region * self.N_SECTIONS > len(image) // 2  # the input really is an amplifier

    def test_the_output_budget_is_not_what_refuses_these(self, tmp_path: Path) -> None:
        """Pin the mechanism.

        ``Budget`` would also stop a big enough amplifier, so a test that only
        watched the blob count could pass for the wrong reason. These inputs
        are kilobytes: eight copies of the whole thing do not come close to the
        64 MiB floor, so the budget is provably not what is refusing them.
        """
        image, region = self._tiled_macho()
        budget = Budget(len(image), what="probe")
        assert not budget.would_exceed(region * self.N_SECTIONS)
        for _ in range(self.N_SECTIONS):
            budget.take(len(image))  # every section emitting the whole file still fits
        assert budget.emitted_blobs == self.N_SECTIONS

    def test_macho_section_reaching_over_its_neighbour_is_refused(self, tmp_path: Path) -> None:
        """``__compute`` swallowing ``__text`` emitted CPU code as GPU code.

        Both extents are inside the file and both start past the load commands,
        so nothing but the layout check can tell this one from an honest image.
        """
        start = _load_commands_end(2)
        agx = b"\xaa" * 64
        cpu = b"HOSTCPUCODE" * 40
        image = macho64(
            [
                {"sectname": b"__compute", "offset": start, "size": len(agx) + len(cpu)},
                {"sectname": b"__text", "offset": start + len(agx), "size": len(cpu)},
            ],
            payload=agx + cpu,
            payload_at=start,
        )
        path = tmp_path / "swallow.dylib"
        path.write_bytes(image)

        with _Warnings() as caught:
            blobs = list(MachoHostIngestPlugin().extract(path))
        assert not any(cpu in b.raw_bytes for b in blobs)
        assert blobs == []
        assert "also claims" in caught.text

    def test_pe_section_reaching_over_its_neighbour_is_refused(self, tmp_path: Path) -> None:
        """``.nv_fatbin`` is padding here; the fatbin lives in ``.rdata``.

        Inflating ``SizeOfRawData`` made the fatbin parser find it anyway, and
        the blob came out labelled ``pe_section:.nv_fatb`` -- bytes from one
        section reported as another's.
        """
        plugin = pe_plugin()
        fatbin = FATBIN.read_bytes()
        honest = pe64([{"name": b".nv_fatbin", "data": b"\x00" * 512}, {"name": b".rdata", "data": fatbin}])
        path = tmp_path / "honest.dll"
        path.write_bytes(honest)
        assert list(plugin.extract(path)) == [], "the padding section holds no fatbin"

        image = mutate_pe_section_field(honest, field_offset=_SIZE_OF_RAW_DATA, value=len(honest) - 512)
        path = tmp_path / "swallow.dll"
        path.write_bytes(image)
        with _Warnings() as caught:
            blobs = list(plugin.extract(path))
        assert blobs == [], "the .rdata payload was emitted as .nv_fatbin's contents"
        assert "also claims" in caught.text


# ---------------------------------------------------------------------------
# 2b. The file can change between the check and the read
# ---------------------------------------------------------------------------


class TestTheFileMayShrinkUnderUs:
    """Extents are validated against the length ``stat()`` reported, and read
    out of a buffer fetched afterwards. Between those two calls the file can be
    rewritten -- a sweep over a directory something else is still writing to is
    the ordinary case, not an exotic one. A raw slice would hand back whatever
    survived; ``read_slice`` is the second check that makes it say so instead.
    """

    def test_macho_emits_nothing_from_a_file_that_shrank_after_the_check(self, tmp_path, monkeypatch) -> None:
        start = _load_commands_end(1)
        agx = b"\xaa" * 4096
        image = macho64([{"sectname": b"__compute", "offset": start, "size": len(agx)}], payload=agx, payload_at=start)
        path = tmp_path / "shrinking.dylib"
        path.write_bytes(image)

        short = image[: start + 16]
        monkeypatch.setattr(Path, "read_bytes", lambda self: short)
        with _Warnings() as caught:
            blobs = list(MachoHostIngestPlugin().extract(path))
        assert blobs == [], "a 16-byte remnant was emitted as a 4096-byte section"
        assert "runs past the end" in caught.text

    def test_pe_emits_nothing_from_a_file_that_shrank_after_the_check(self, tmp_path, monkeypatch) -> None:
        plugin = pe_plugin()
        fatbin = FATBIN.read_bytes()
        image = pe64([{"name": b".nv_fatbin", "data": fatbin}])
        path = tmp_path / "shrinking.dll"
        path.write_bytes(image)

        short = image[: len(image) - _PE_FILE_ALIGNMENT]
        monkeypatch.setattr(Path, "read_bytes", lambda self: short)
        with _Warnings() as caught:
            blobs = list(plugin.extract(path))
        assert blobs == []
        assert "runs past the end" in caught.text


# ---------------------------------------------------------------------------
# 3. The rule is "fits the file", not "is small"
# ---------------------------------------------------------------------------


class TestHonestImagesStillExtract:
    def test_the_committed_dylib_still_yields_its_fatbin(self) -> None:
        blobs = list(MachoHostIngestPlugin().extract(DYLIB))
        assert len(blobs) == 1
        assert blobs[0].vendor == "nvidia"

    def test_the_committed_dll_still_yields_its_fatbin(self) -> None:
        blobs = list(pe_plugin().extract(DLL))
        assert len(blobs) == 1
        assert blobs[0].vendor == "nvidia"

    @pytest.mark.parametrize("megabytes", [1, 8])
    def test_a_large_but_honest_section_is_not_rejected_for_its_size(self, tmp_path: Path, megabytes: int) -> None:
        """A real binary's GPU section can be tens of megabytes.

        The bar is that an extent fits the file, so there is no size at which a
        well-formed section stops being read.
        """
        agx = b"\xaa" * (megabytes * 1024 * 1024)
        start = _load_commands_end(1)
        image = macho64([{"sectname": b"__compute", "offset": start, "size": len(agx)}], payload=agx, payload_at=start)
        path = tmp_path / f"big_{megabytes}.dylib"
        path.write_bytes(image)

        blobs = list(MachoHostIngestPlugin().extract(path))
        assert len(blobs) == 1
        assert blobs[0].raw_bytes == agx

    def test_two_honest_sections_side_by_side_both_extract(self, tmp_path: Path) -> None:
        """Adjacent extents share a boundary but no bytes, so both survive."""
        start = _load_commands_end(2)
        first, second = b"\xaa" * 128, b"\xbb" * 128
        image = macho64(
            [
                {"sectname": b"__compute", "offset": start, "size": len(first)},
                {"sectname": b"__vertex", "offset": start + len(first), "size": len(second)},
            ],
            payload=first + second,
            payload_at=start,
        )
        path = tmp_path / "adjacent.dylib"
        path.write_bytes(image)

        blobs = list(MachoHostIngestPlugin().extract(path))
        assert [b.raw_bytes for b in blobs] == [first, second]


# ---------------------------------------------------------------------------
# 4. detect() and extract() answer the same question
# ---------------------------------------------------------------------------


class TestDetectAgreesWithExtract:
    def _macho_cases(self, tmp_path: Path) -> list[Path]:
        start = _load_commands_end(1)
        agx = b"\xaa" * 256
        cases = {
            "honest.dylib": macho64(
                [{"sectname": b"__compute", "offset": start, "size": len(agx)}], payload=agx, payload_at=start
            ),
            "four_gig.dylib": macho64(
                [{"sectname": b"__compute", "offset": start, "size": 0xFFFFF000}], payload=agx, payload_at=start
            ),
            "in_header.dylib": macho64([{"sectname": b"__compute", "offset": 0, "size": 64}], payload=agx),
            "past_eof.dylib": macho64(
                [{"sectname": b"__compute", "offset": start + 4096, "size": 64}], payload=agx, payload_at=start
            ),
        }
        out = []
        for name, image in cases.items():
            path = tmp_path / name
            path.write_bytes(image)
            out.append(path)
        return out

    def test_macho_never_extracts_from_a_file_it_did_not_claim(self, tmp_path: Path) -> None:
        plugin = MachoHostIngestPlugin()
        for path in self._macho_cases(tmp_path):
            head = path.open("rb").read(1024)
            claimed = plugin.detect(path, head)
            blobs = list(plugin.extract(path))
            assert claimed or not blobs, f"{path.name}: extract() produced blobs detect() disclaimed"

    def test_pe_never_extracts_from_a_file_it_did_not_claim(self, tmp_path: Path) -> None:
        plugin = pe_plugin()
        raw = DLL.read_bytes()
        cases = {
            "honest.dll": raw,
            "four_gig.dll": mutate_pe_section_field(raw, field_offset=_SIZE_OF_RAW_DATA, value=0xFFFFF000),
            "in_header.dll": mutate_pe_section_field(raw, field_offset=_POINTER_TO_RAW_DATA, value=0),
            "past_eof.dll": mutate_pe_section_field(raw, field_offset=_POINTER_TO_RAW_DATA, value=len(raw) + 0x1000),
        }
        for name, image in cases.items():
            path = tmp_path / name
            path.write_bytes(image)
            head = image[:1024]
            claimed = plugin.detect(path, head)
            blobs = list(plugin.extract(path))
            assert claimed or not blobs, f"{name}: extract() produced blobs detect() disclaimed"

    def test_pe_without_pefile_raises_a_typed_error_naming_the_extra(self, tmp_path: Path, monkeypatch) -> None:
        """``extract()`` raised a bare ``ImportError`` naming a module.

        ``detect()`` caught it and answered False; ``extract()`` let it out, so
        the same missing dependency was a shrug on one path and an untyped
        crash on the other.
        """
        plugin = pe_plugin()
        monkeypatch.setitem(sys.modules, "pefile", None)
        with pytest.raises(UnsupportedFormatError) as excinfo:
            list(plugin.extract(DLL))
        assert "gpu-extract[pe]" in str(excinfo.value)
        with _Warnings() as caught:
            assert plugin.detect(DLL, DLL.read_bytes()[:1024]) is False
        assert "gpu-extract[pe]" in caught.text


# ---------------------------------------------------------------------------
# 5. The fixture, checked against the ABI rather than against the parser
# ---------------------------------------------------------------------------


class TestCommittedFixtureMatchesTheSpec:
    """``fixtures/macho/build_minimal_macho.py`` packs the fixture with struct
    format strings character-identical to the parser's, so the existing tests
    can only show that builder and parser agree. These read the committed
    bytes with an independent decoder written from ``mach-o/loader.h``, and
    check the section it describes against the ``saxpy.fatbin`` file the
    builder embedded -- neither of which can be made to agree with a wrong
    layout.
    """

    def test_the_abi_record_sizes_are_what_the_fixture_uses(self) -> None:
        assert (MACH_HEADER_64_SIZE, SEGMENT_COMMAND_64_SIZE, SECTION_64_SIZE) == (32, 72, 80)

    def test_an_independent_decoder_reads_the_same_section_table(self) -> None:
        raw = DYLIB.read_bytes()
        assert decode_macho64_sections(raw) == MachoHostIngestPlugin()._gpu_sections(DYLIB)

    def test_the_declared_extent_holds_exactly_the_embedded_fatbin(self) -> None:
        """The strongest statement available without a real Mach-O: the bytes
        the section header points at are byte-for-byte the fatbin fixture."""
        raw = DYLIB.read_bytes()
        (name, offset, size), *rest = decode_macho64_sections(raw)
        assert (name, rest) == ("__nv_fatbin", [])
        assert raw[offset : offset + size] == FATBIN.read_bytes()
        assert offset >= _load_commands_end(1)
        assert offset + size <= len(raw)


# ---------------------------------------------------------------------------
# 6. supported_magic_bytes is a stable list
# ---------------------------------------------------------------------------


def test_macho_supported_magic_bytes_is_the_same_list_in_every_process() -> None:
    """It was ``list(frozenset)``: hash order, randomised per interpreter."""
    script = "from gpu_extract.plugins.macho_host import MachoHostIngestPlugin as P; print(P.supported_magic_bytes)"
    seen = {
        subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout.strip()
        for seed in ("0", "1", "2", "12345")
    }
    assert len(seen) == 1, seen
    assert len(MachoHostIngestPlugin.supported_magic_bytes) == 6  # four thin magics, two fat
