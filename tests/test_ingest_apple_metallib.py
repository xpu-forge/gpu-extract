# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for Apple AGX (Metal shader) Mach-O ingest.

Builds a byte-accurate minimal Mach-O carrying a ``__TEXT,__compute`` section of
raw AGX code and asserts the ingest yields a ``vendor="apple"`` blob — the path
that gets code out of Metal-shader Mach-O images. ``MTLB`` containers are not
parsed, and there is no committed fixture, so this path is experimental.
"""

from __future__ import annotations

import struct
from pathlib import Path

from gpu_extract.plugins.macho_host import _APPLE_AGX_SECTIONS, MachoHostIngestPlugin, _is_gpu_section


def _build_macho_with_section(sectname: bytes, payload: bytes) -> bytes:
    """Construct a minimal 64-bit little-endian Mach-O with one section in
    ``__TEXT`` holding *payload*, matching the parser's struct layout."""
    hdr_fmt = "<IIIIIIII"  # magic cpu cpusub filetype ncmds sizecmds flags reserved
    seg_fmt = "<16sQQQQIIII"  # segname vmaddr vmsize fileoff filesize maxprot initprot nsects flags
    sec_fmt = "<16s16sQQIIIIIIII"  # sectname segname addr size offset align reloff nreloc flags r1 r2 r3
    lc_prefix = "<II"  # cmd cmdsize

    seg_hdr_size = struct.calcsize(seg_fmt)
    sec_rec_size = struct.calcsize(sec_fmt)
    lc_size = struct.calcsize(lc_prefix) + seg_hdr_size + sec_rec_size
    hdr_size = struct.calcsize(hdr_fmt)
    sec_offset = hdr_size + lc_size  # payload placed right after the headers

    header = struct.pack(hdr_fmt, 0xFEEDFACF, 0, 0, 0x6, 1, lc_size, 0, 0)
    lc = struct.pack(lc_prefix, 0x19, lc_size)  # LC_SEGMENT_64
    seg = struct.pack(seg_fmt, b"__TEXT", 0, 0, sec_offset, len(payload), 7, 5, 1, 0)
    sec = struct.pack(sec_fmt, sectname, b"__TEXT", 0, len(payload), sec_offset, 0, 0, 0, 0, 0, 0, 0)
    return header + lc + seg + sec + payload


class TestAppleSectionRecognition:
    def test_metal_sections_recognized(self) -> None:
        for name in ("__compute", "__fragment", "__vertex", "__kernel", "__visible"):
            assert _is_gpu_section(name)

    def test_normal_text_not_recognized(self) -> None:
        # The normal CPU code section must NOT be picked up as GPU code.
        assert not _is_gpu_section("__text")

    def test_set_matches_audit_harness(self) -> None:
        assert _APPLE_AGX_SECTIONS == {
            "__compute",
            "__fragment",
            "__vertex",
            "__kernel",
            "__visible",
        }


class TestAppleMachoExtract:
    def test_extract_yields_apple_blob(self, tmp_path: Path) -> None:
        payload = b"\xde\xad\xbe\xef" * 8  # stand-in AGX bytes
        macho = _build_macho_with_section(b"__compute", payload)
        f = tmp_path / "shader.metallib"
        f.write_bytes(macho)

        plugin = MachoHostIngestPlugin()
        assert plugin.detect(f, macho[:4]) is True

        blobs = list(plugin.extract(f))
        assert len(blobs) == 1
        blob = blobs[0]
        assert blob.vendor == "apple"
        assert blob.container_format == "macho_metallib"
        assert blob.raw_bytes == payload
        assert "macho_section:__compute" in blob.extraction_path

    def test_non_gpu_macho_yields_nothing(self, tmp_path: Path) -> None:
        macho = _build_macho_with_section(b"__text", b"\x00" * 16)
        f = tmp_path / "plain.dylib"
        f.write_bytes(macho)
        plugin = MachoHostIngestPlugin()
        assert plugin.detect(f, macho[:4]) is False
        assert list(plugin.extract(f)) == []
