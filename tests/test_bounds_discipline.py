# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Hostile-input regression tests for the shared bounds discipline.

Each test here pins one defect that a crafted container could reach: an
unbounded allocation, a quadratic scan, a write into the directory being
scanned, or an exception other than :class:`ExtractError` escaping a plugin.
The contract these enforce is that a malformed or hostile input raises
``ExtractError`` and nothing else, in bounded time and bounded memory.
"""

from __future__ import annotations

import io
import json
import os
import resource
import struct
import time
import zipfile
from pathlib import Path

import pytest

from gpu_extract import _elf, iter_plugins
from gpu_extract._safe import Budget, DisjointRanges, read_slice, u16, u32, u64
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_clang_bundle import AmdClangBundleIngestPlugin
from gpu_extract.plugins.amd_offload import AmdOffloadIngestPlugin
from gpu_extract.plugins.cubin import CubinIngestPlugin
from gpu_extract.plugins.gsp import GspRiscvIngestPlugin
from gpu_extract.plugins.host_elf import HostElfIngestPlugin
from gpu_extract.plugins.macho_host import MachoHostIngestPlugin
from gpu_extract.plugins.nvgi import NvgiVbiosIngestPlugin
from gpu_extract.plugins.pytorch import PyTorchIngestPlugin
from gpu_extract.plugins.safetensors import SafetensorsIngestPlugin
from gpu_extract.plugins.ze_binary import ZeBinaryIngestPlugin

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def elf64(e_machine: int, e_flags: int, sections: list[dict], *, shstrndx: int, body: bytes = b"") -> bytes:
    """Assemble a 64-bit LE ELF with a caller-supplied section header table."""
    shoff = 64 + len(body)
    hdr = bytearray(64)
    hdr[0:4] = b"\x7fELF"
    hdr[4] = 2  # ELFCLASS64
    hdr[5] = 1  # little-endian
    hdr[6] = 1
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        hdr,
        16,
        1,
        e_machine,
        1,
        0,
        0,
        shoff,
        e_flags,
        64,
        0,
        0,
        64,
        len(sections),
        shstrndx,
    )
    table = b"".join(
        struct.pack(
            "<IIQQQQIIQQ",
            s.get("name", 0),
            s.get("type", 1),
            s.get("flags", 0),
            s.get("addr", 0),
            s.get("offset", 0),
            s.get("size", 0),
            s.get("link", 0),
            s.get("info", 0),
            s.get("align", 1),
            s.get("entsize", 0),
        )
        for s in sections
    )
    return bytes(hdr) + body + table


def strtab_bomb(machine: int, flags: int, size: int = 16 * 1024 * 1024) -> bytes:
    """An ELF whose section-name string table is *size* bytes of NULs.

    The eager string-table reader kept one dict entry per NUL byte.
    """
    names = b"\x00" * size
    secs = [{"type": 0}, {"name": 0, "type": 3, "offset": 64, "size": size}]
    return elf64(machine, flags, secs, shstrndx=1, body=names)


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---------------------------------------------------------------------------
# _safe: the primitives themselves
# ---------------------------------------------------------------------------


class TestSafeReaders:
    @pytest.mark.parametrize(
        "reader, offset",
        [(u16, 7), (u32, 5), (u64, 1), (u16, -1), (u32, 1 << 40)],
    )
    def test_out_of_range_reads_raise_extract_error(self, reader, offset) -> None:
        with pytest.raises(ExtractError):
            reader(b"\x00" * 8, offset)

    def test_in_range_reads_match_struct(self) -> None:
        data = struct.pack("<HIQ", 0x1234, 0xDEADBEEF, 0xFEEDFACECAFEBEEF)
        assert u16(data, 0) == 0x1234
        assert u32(data, 2) == 0xDEADBEEF
        assert u64(data, 6) == 0xFEEDFACECAFEBEEF

    def test_read_slice_rejects_overrun_rather_than_clamping(self) -> None:
        # Plain slicing would silently return 4 bytes here; a parser that asked
        # for 10 must be told it cannot have them.
        with pytest.raises(ExtractError):
            read_slice(b"abcd", 0, 10, "payload")
        assert read_slice(b"abcd", 1, 2, "payload") == b"bc"

    def test_budget_caps_cumulative_bytes(self) -> None:
        budget = Budget(1024, ratio=2, floor=0, what="test")
        budget.take(2048)
        with pytest.raises(ExtractError, match="ceiling"):
            budget.take(1)

    def test_budget_caps_blob_count(self) -> None:
        budget = Budget(1 << 30, max_blobs=3, what="test")
        for _ in range(3):
            budget.take(1)
        with pytest.raises(ExtractError, match="more than 3 blobs"):
            budget.take(1)

    def test_disjoint_ranges_rejects_every_kind_of_overlap(self) -> None:
        claimed = DisjointRanges()
        claimed.claim(100, 100, "a")  # [100, 200)
        claimed.claim(300, 100, "b")  # [300, 400)
        claimed.claim(200, 100, "c")  # [200, 300) -- exactly abutting is fine
        for start, length in [(100, 1), (150, 10), (99, 2), (250, 200), (0, 1000)]:
            with pytest.raises(ExtractError, match="overlaps"):
                claimed.claim(start, length, "clash")

    def test_disjoint_ranges_rejects_negative(self) -> None:
        with pytest.raises(ExtractError):
            DisjointRanges().claim(-1, 10, "neg")


class TestLazyStringTable:
    """The lazy table must answer exactly what the eager dict answered."""

    def _eager(self, buf: bytes) -> dict[int, str]:
        strings: dict[int, str] = {}
        pos = 0
        while pos < len(buf):
            end = buf.find(b"\x00", pos)
            if end < 0:
                end = len(buf)
            strings[pos] = buf[pos:end].decode("ascii", errors="replace")
            pos = end + 1
        return strings

    @pytest.mark.parametrize(
        "buf",
        [
            b"",
            b"\x00",
            b"\x00\x00\x00",
            b".text\x00.data\x00",
            b"no_terminator",
            b"\x00.nv_fatbin\x00\x00.strtab\x00",
            b"\xff\xfe\x00abc\x00",
        ],
    )
    def test_matches_the_eager_map_at_every_offset(self, buf: bytes) -> None:
        eager = self._eager(buf)
        table = _elf.StringTable(buf)
        for offset in range(-2, len(buf) + 3):
            assert table.get(offset, "") == eager.get(offset, ""), offset

    def test_out_of_bounds_table_reads_as_empty(self) -> None:
        assert _elf.read_string_table(b"abc", 2, 99).get(0, "") == ""

    def test_mid_string_offsets_have_no_entry(self) -> None:
        table = _elf.StringTable(b"\x00.nv_fatbin\x00")
        assert table.get(1) == ".nv_fatbin"  # a real string start
        assert table.get(4) == ""  # points into the middle of it

    def test_sixteen_mib_of_nuls_costs_nothing(self) -> None:
        """One dict entry per NUL byte used to cost ~1.4 GiB of RSS."""
        before = peak_rss_mb()
        table = _elf.read_string_table(b"\x00" * (16 * 1024 * 1024), 0, 16 * 1024 * 1024)
        assert table.get(0) == ""
        assert peak_rss_mb() - before < 200


# ---------------------------------------------------------------------------
# 1. No writing into the directory that holds the input
# ---------------------------------------------------------------------------


class TestNoWritesBesideTheInput:
    """The clang-bundle payload of a PE/Mach-O section is parsed in memory.

    It used to be handed over by writing a temporary ``*.co`` beside the input:
    out of scope for a tool pointed at malware samples, fatal on a read-only
    directory, and -- because ``.co`` is an extension another plugin claims --
    re-ingested on the next scan if the process was killed before cleanup.
    """

    @staticmethod
    def _bundle() -> bytes:
        payload = elf64(224, 0x41, [{"type": 0}], shstrndx=0)
        triple = "hipv4-amdgcn-amd-amdhsa--gfx1100"
        buf = bytearray(4096)
        buf[0:24] = b"__CLANG_OFFLOAD_BUNDLE__"
        struct.pack_into("<Q", buf, 24, 1)
        struct.pack_into("<QQQ", buf, 32, 512, len(payload), len(triple))
        buf[56 : 56 + len(triple)] = triple.encode()
        buf[512 : 512 + len(payload)] = payload
        return bytes(buf)

    @staticmethod
    def _pe(payload: bytes) -> bytes:
        e_lfanew, opt_size, raw_ptr = 0x80, 240, 0x400
        dos = bytearray(e_lfanew)
        dos[0:2] = b"MZ"
        struct.pack_into("<I", dos, 0x3C, e_lfanew)
        coff = b"PE\x00\x00" + struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, opt_size, 0x2022)
        opt = bytearray(opt_size)
        struct.pack_into("<H", opt, 0, 0x20B)
        struct.pack_into("<I", opt, 32, 0x1000)
        struct.pack_into("<I", opt, 36, 0x200)
        struct.pack_into("<I", opt, 56, 0x3000)
        struct.pack_into("<I", opt, 60, 0x400)
        sec = (
            b".nv_fatb".ljust(8, b"\x00")
            + struct.pack("<IIII", len(payload), 0x1000, len(payload), raw_ptr)
            + struct.pack("<IIHHI", 0, 0, 0, 0, 0x40000040)
        )
        out = bytearray(raw_ptr + len(payload))
        out[0:e_lfanew] = dos
        out[e_lfanew : e_lfanew + len(coff)] = coff
        out[e_lfanew + len(coff) : e_lfanew + len(coff) + opt_size] = opt
        start = e_lfanew + len(coff) + opt_size
        out[start : start + 40] = sec
        out[raw_ptr : raw_ptr + len(payload)] = payload
        return bytes(out)

    @staticmethod
    def _macho(payload: bytes) -> bytes:
        seg_fmt, sec_fmt = "<16sQQQQIIII", "<16s16sQQIIIIIIII"
        cmdsize = 8 + struct.calcsize(seg_fmt) + struct.calcsize(sec_fmt)
        off = 32 + cmdsize
        return (
            struct.pack("<IIIIIIII", 0xFEEDFACF, 0x01000007, 3, 6, 1, cmdsize, 0, 0)
            + struct.pack("<II", 0x19, cmdsize)
            + struct.pack(seg_fmt, b"__DATA", 0, 0, off, len(payload), 7, 3, 1, 0)
            + struct.pack(
                sec_fmt,
                b"__nv_fatbin".ljust(16, b"\x00"),
                b"__DATA".ljust(16, b"\x00"),
                0,
                len(payload),
                off,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
            + payload
        )

    def _cases(self, tmp_path: Path):
        bundle = self._bundle()
        return [
            (PeHostPluginFactory(), tmp_path / "host.dll", self._pe(bundle), "pe_section:.nv_fatb"),
            (MachoHostIngestPlugin(), tmp_path / "host.dylib", self._macho(bundle), "macho_section:__nv_fatbin"),
        ]

    def test_extraction_leaves_no_residue_in_the_source_directory(self, tmp_path: Path) -> None:
        for plugin, path, data, _ in self._cases(tmp_path):
            path.write_bytes(data)
            before = set(os.listdir(tmp_path))
            blobs = list(plugin.extract(path))
            assert blobs, f"{plugin.name} extracted nothing"
            assert set(os.listdir(tmp_path)) == before, f"{plugin.name} wrote into the source directory"

    def test_extraction_path_carries_no_temporary_filename(self, tmp_path: Path) -> None:
        for plugin, path, data, expected_step in self._cases(tmp_path):
            path.write_bytes(data)
            for blob in plugin.extract(path):
                assert blob.extraction_path == [
                    path.name,
                    expected_step,
                    "clang_bundle[0]:hipv4-amdgcn-amd-amdhsa--gfx1100",
                ]
                assert blob.source_artifact == path

    def test_read_only_source_directory_still_extracts(self, tmp_path: Path) -> None:
        """A read-only directory used to produce an uncaught PermissionError."""
        for plugin, path, data, _ in self._cases(tmp_path):
            sub = tmp_path / f"ro_{plugin.name}"
            sub.mkdir()
            target = sub / path.name
            target.write_bytes(data)
            sub.chmod(0o500)
            try:
                blobs = list(plugin.extract(target))
                assert len(blobs) == 1
            finally:
                sub.chmod(0o700)


def PeHostPluginFactory():  # noqa: N802 - a factory, so the import can be skipped
    pefile = pytest.importorskip("pefile")
    assert pefile is not None
    from gpu_extract.plugins.pe_host import PeHostIngestPlugin

    return PeHostIngestPlugin()


# ---------------------------------------------------------------------------
# 3. Amplification
# ---------------------------------------------------------------------------


class TestAmplification:
    def test_nvgi_option_roms_are_capped_and_disjoint(self, tmp_path: Path) -> None:
        """1 MiB of tiled option-ROM headers used to emit 28,561 blobs / 3.5 GiB."""
        size = 1024 * 1024
        img = 255 * 512
        buf = bytearray(size)
        buf[0:4] = b"NVGI"
        planted = 0
        for off in range(0x1000, size - img, 32):
            buf[off : off + 2] = b"\x55\xaa"
            buf[off + 2] = 255
            struct.pack_into("<H", buf, off + 0x18, 0x1C)
            buf[off + 0x1C : off + 0x20] = b"PCIR"
            planted += 1
        assert planted > 20000, "the input must actually be an amplification bomb"
        path = tmp_path / "bomb.rom"
        path.write_bytes(bytes(buf))

        blobs = list(NvgiVbiosIngestPlugin().extract(path))
        emitted = sum(len(b.raw_bytes) for b in blobs)
        assert len(blobs) <= 9  # the VBIOS blob plus at most _MAX_PCI_OPROMS ROMs
        assert emitted < 4 * size
        # Every emitted option ROM occupies its own bytes.
        spans = sorted(
            (b.container_metadata["offset_in_parent"], b.container_metadata["size_bytes"])
            for b in blobs
            if b.container_format == "pci_option_rom"
        )
        for (a_off, a_len), (b_off, _) in zip(spans, spans[1:]):
            assert a_off + a_len <= b_off

    def test_clang_bundle_rejects_entries_that_claim_the_same_bytes(self, tmp_path: Path) -> None:
        """8,191 entries each declaring the whole file emitted 2.0 GiB."""
        size = 256 * 1024
        triple = "x-amdgcn"
        buf = bytearray(size)
        buf[0:24] = b"__CLANG_OFFLOAD_BUNDLE__"
        n_entries = (size - 32) // (24 + len(triple))
        struct.pack_into("<Q", buf, 24, n_entries)
        pos = 32
        for _ in range(n_entries):
            struct.pack_into("<QQQ", buf, pos, 0, size, len(triple))
            pos += 24
            buf[pos : pos + len(triple)] = triple.encode()
            pos += len(triple)
        path = tmp_path / "bomb.co"
        path.write_bytes(bytes(buf))

        with pytest.raises(ExtractError, match="overlaps"):
            list(AmdClangBundleIngestPlugin().extract(path))

    def test_clang_bundle_still_reads_sequential_entries(self, tmp_path: Path) -> None:
        """The overlap rule must not reject a normal, well-formed bundle."""
        triple = "hipv4-amdgcn-amd-amdhsa--gfx1100"
        payloads = [elf64(224, 0x41, [{"type": 0}], shstrndx=0) for _ in range(3)]
        header = 32 + 3 * (24 + len(triple))
        buf = bytearray(header + sum(len(p) for p in payloads))
        buf[0:24] = b"__CLANG_OFFLOAD_BUNDLE__"
        struct.pack_into("<Q", buf, 24, 3)
        pos, data_pos = 32, header
        for payload in payloads:
            struct.pack_into("<QQQ", buf, pos, data_pos, len(payload), len(triple))
            pos += 24
            buf[pos : pos + len(triple)] = triple.encode()
            pos += len(triple)
            buf[data_pos : data_pos + len(payload)] = payload
            data_pos += len(payload)
        path = tmp_path / "ok.co"
        path.write_bytes(bytes(buf))
        assert len(list(AmdClangBundleIngestPlugin().extract(path))) == 3

    def test_gsp_nested_elfs_are_capped_and_disjoint(self, tmp_path: Path) -> None:
        """A .fwimage packed with ELF headers used to emit 0.5 GiB from 256 KiB."""
        fw_size = 240 * 1024
        fw = bytearray(fw_size)
        for off in range(0, fw_size - 0x1000, 0x40):
            fw[off : off + 4] = b"\x7fELF"
            fw[off + 4], fw[off + 5] = 2, 1
            struct.pack_into("<H", fw, off + 0x10, 2)
            struct.pack_into("<H", fw, off + 0x12, 0xF3)
            struct.pack_into("<Q", fw, off + 0x18, 0x1000)
            struct.pack_into("<Q", fw, off + 0x28, fw_size - off - 16 * 64)
            struct.pack_into("<H", fw, off + 0x3A, 64)
            struct.pack_into("<H", fw, off + 0x3C, 16)
        names = b"\x00.fwimage\x00.shstrtab\x00"
        body = bytes(fw) + names
        secs = [
            {"type": 0},
            {"name": 1, "type": 1, "offset": 64, "size": fw_size},
            {"name": 10, "type": 3, "offset": 64 + fw_size, "size": len(names)},
        ]
        path = tmp_path / "gsp.bin"
        path.write_bytes(elf64(0xF3, 0, secs, shstrndx=2, body=body))

        blobs = list(GspRiscvIngestPlugin().extract(path))
        emitted = sum(len(b.raw_bytes) for b in blobs)
        assert emitted < 8 * path.stat().st_size
        nested = [b for b in blobs if b.container_format == "riscv64_elf"]
        spans = sorted(
            (b.container_metadata["fwimage_offset_bytes"], b.container_metadata["size_bytes"]) for b in nested
        )
        for (a_off, a_len), (b_off, _) in zip(spans, spans[1:]):
            assert a_off + a_len <= b_off

    @pytest.mark.parametrize(
        "plugin, machine, flags, suffix",
        [
            (CubinIngestPlugin(), 190, 0x50, ".cubin"),
            (AmdOffloadIngestPlugin(), 224, 0x41, ".co"),
            (ZeBinaryIngestPlugin(), 205, 0x19, ".bin"),
        ],
    )
    def test_string_table_of_nuls_is_cheap_in_all_three_elf_plugins(
        self, plugin, machine, flags, suffix, tmp_path: Path
    ) -> None:
        """Three copies of one eager parser meant this cost 1.4 GiB three times."""
        path = tmp_path / f"strtab{suffix}"
        path.write_bytes(strtab_bomb(machine, flags))
        before = peak_rss_mb()
        start = time.monotonic()
        blobs = list(plugin.extract(path))
        assert len(blobs) == 1
        assert time.monotonic() - start < 5.0
        assert peak_rss_mb() - before < 400

    def test_amd_offload_scan_is_linear_not_quadratic(self, tmp_path: Path) -> None:
        """A section of dense ELF magics took 127 s; each hit copied the tail."""
        size = 4 * 1024 * 1024
        names = b"\x00.hip_fatbin\x00.shstrtab\x00"
        body = b"\x7fELF" * (size // 4) + names
        secs = [
            {"type": 0},
            {"name": 1, "type": 1, "offset": 64, "size": size},
            {"name": 13, "type": 3, "offset": 64 + size, "size": len(names)},
        ]
        path = tmp_path / "quadratic.so"
        path.write_bytes(elf64(62, 0, secs, shstrndx=2, body=body))
        start = time.monotonic()
        list(AmdOffloadIngestPlugin().extract(path))
        assert time.monotonic() - start < 10.0

    def test_pytorch_refuses_an_oversized_zip_member(self, tmp_path: Path) -> None:
        """A member expanding past the cap used to be read whole (4.1 GB RSS)."""
        bio = io.BytesIO()
        with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.writestr("archive/version", "3\n")
            zf.writestr("archive/data.pkl", b"\x00" * (128 * 1024 * 1024))
        path = tmp_path / "bomb.pt"
        path.write_bytes(bio.getvalue())
        assert path.stat().st_size < 1024 * 1024  # a genuine bomb: tiny on disk

        before = peak_rss_mb()
        assert list(PyTorchIngestPlugin().extract(path)) == []
        assert peak_rss_mb() - before < 300


# ---------------------------------------------------------------------------
# 4. Only ExtractError escapes
# ---------------------------------------------------------------------------


class TestOnlyExtractErrorEscapes:
    @pytest.mark.parametrize("payload", [b"[]", b"1234", b'"x"', b"null", b"true"])
    def test_safetensors_header_that_is_not_an_object(self, payload: bytes, tmp_path: Path) -> None:
        """Ten-byte files raised AttributeError / TypeError."""
        path = tmp_path / "m.safetensors"
        path.write_bytes(struct.pack("<Q", len(payload)) + payload)
        assert list(SafetensorsIngestPlugin().extract(path)) == []

    def test_safetensors_header_nested_past_the_recursion_limit(self, tmp_path: Path) -> None:
        blob = b"[" * 200000 + b"]" * 200000
        path = tmp_path / "deep.safetensors"
        path.write_bytes(struct.pack("<Q", len(blob)) + blob)
        assert list(SafetensorsIngestPlugin().extract(path)) == []

    def test_safetensors_metadata_that_is_not_an_object(self, tmp_path: Path) -> None:
        blob = json.dumps({"__metadata__": [1, 2, 3], "w": {}}).encode()
        path = tmp_path / "m.safetensors"
        path.write_bytes(struct.pack("<Q", len(blob)) + blob)
        assert list(SafetensorsIngestPlugin().extract(path)) == []

    @staticmethod
    def _ze_with_zeinfo(text: bytes) -> bytes:
        names = b"\x00.ze_info\x00.shstrtab\x00"
        secs = [
            {"type": 0},
            {"name": 1, "type": 1, "offset": 64, "size": len(text)},
            {"name": 10, "type": 3, "offset": 64 + len(text), "size": len(names)},
        ]
        return elf64(205, 0x19, secs, shstrndx=2, body=text + names)

    @pytest.mark.parametrize(
        "value, why",
        [
            ("²", "isdigit() is true for a superscript that int() rejects"),
            ("9" * 5000, "int-from-string is capped at 4300 digits since 3.11"),
            ("٠١", "Arabic-Indic digits are isdigit() but not int()-able"),
            ("①", "circled digit one"),
        ],
    )
    def test_ze_info_numeric_fields_that_int_refuses(self, value: str, why: str, tmp_path: Path) -> None:
        path = tmp_path / "k.bin"
        path.write_bytes(self._ze_with_zeinfo(f"- name: k\n  simd_size: {value}\n".encode()))
        blobs = list(ZeBinaryIngestPlugin().extract(path))
        assert len(blobs) == 1, why
        kernels = blobs[0].container_metadata.get("ze_info", {}).get("kernels", {})
        assert "simd_size" not in kernels.get("k", {})

    def test_ze_info_ordinary_numbers_still_parse(self, tmp_path: Path) -> None:
        path = tmp_path / "k.bin"
        path.write_bytes(self._ze_with_zeinfo(b"- name: k\n  simd_size: 32\n  grf_count: 128\n  slm_size: 0\n"))
        kernels = list(ZeBinaryIngestPlugin().extract(path))[0].container_metadata["ze_info"]["kernels"]
        assert kernels["k"] == {"simd_size": 32, "grf_count": 128, "slm_size": 0}

    @pytest.mark.parametrize("method", [99, 12, 14])
    def test_pytorch_unsupported_compression_method(self, method: int, tmp_path: Path) -> None:
        """zipfile raises NotImplementedError, which used to escape."""
        bio = io.BytesIO()
        with zipfile.ZipFile(bio, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("archive/version", "3\n")
            zf.writestr("archive/data.pkl", b"cposix\nsystem\n")
        raw = bytearray(bio.getvalue())
        for i in range(len(raw) - 4):
            if raw[i : i + 4] == b"PK\x03\x04":
                struct.pack_into("<H", raw, i + 8, method)
            elif raw[i : i + 4] == b"PK\x01\x02":
                struct.pack_into("<H", raw, i + 10, method)
        path = tmp_path / "bad.pt"
        path.write_bytes(bytes(raw))
        assert list(PyTorchIngestPlugin().extract(path)) == []

    def test_pytorch_truncated_archive(self, tmp_path: Path) -> None:
        bio = io.BytesIO()
        with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("archive/data.pkl", b"\x80\x04." + b"padding" * 200)
        raw = bio.getvalue()
        path = tmp_path / "trunc.pt"
        path.write_bytes(raw[: len(raw) // 2] + raw[-96:])
        assert list(PyTorchIngestPlugin().extract(path)) == []

    def test_host_elf_detect_and_extract_agree_on_a_broken_section_table(self, tmp_path: Path) -> None:
        """e_shentsize below the layout size passed the bounds check, and the
        read that followed ran off the end -- as struct.error, out of
        extract(), on a file detect() had already rejected."""
        raw = bytearray(200)
        raw[0:4] = b"\x7fELF"
        raw[4], raw[5], raw[6] = 2, 1, 1
        struct.pack_into("<HHIQQQIHHHHHH", raw, 16, 3, 62, 1, 0, 0, len(raw) - 8, 0, 64, 0, 0, 8, 1, 0)
        path = tmp_path / "broken.so"
        path.write_bytes(bytes(raw))

        plugin = HostElfIngestPlugin()
        claimed = plugin.detect(path, bytes(raw)[:4096])
        blobs = list(plugin.extract(path))
        assert claimed is False
        assert blobs == []


# ---------------------------------------------------------------------------
# 5. detect() must not read whole files
# ---------------------------------------------------------------------------


class TestDetectDoesNotReadWholeFiles:
    """``base.py`` documents ``detect`` as a cheap sniff over ``content_head``.

    Four plugins called ``read_bytes()`` (or handed the path to ``pefile``)
    from inside it, so a 3 GiB sparse ELF raised ``MemoryError`` out of
    detection.
    """

    CASES = [
        ("gsp_riscv", "fixtures", None),
        ("host_elf", "fixtures", None),
        ("macho_host", "macho/minimal_with_fatbin.dylib", None),
        ("pe_host", "pe/minimal_with_fatbin.dll", "pefile"),
    ]

    @pytest.mark.parametrize("name, rel, needs", CASES)
    def test_detect_never_calls_read_bytes(self, name, rel, needs, monkeypatch, tmp_path) -> None:
        if needs:
            pytest.importorskip(needs)
        plugin = next(p for p in iter_plugins() if p.name == name)

        def forbidden(self, *a, **kw):
            raise AssertionError(f"{name}.detect() called read_bytes() on {self}")

        monkeypatch.setattr(Path, "read_bytes", forbidden)

        candidates = [p for p in (FIXTURES / rel).rglob("*") if p.is_file()] if rel == "fixtures" else [FIXTURES / rel]
        for path in candidates:
            head = path.open("rb").read(4096)
            plugin.detect(path, head)  # must not raise

    def test_detect_on_a_huge_sparse_elf_does_not_exhaust_memory(self, tmp_path: Path) -> None:
        path = tmp_path / "sparse.bin"
        with path.open("wb") as fh:
            fh.write(b"\x7fELF\x02\x01\x01" + b"\x00" * 9 + struct.pack("<HH", 1, 0xF3))
            fh.truncate(3 * 1024 * 1024 * 1024)
        head = path.open("rb").read(4096)
        before = peak_rss_mb()
        for plugin in iter_plugins():
            # The assertion is that this returns at all: MemoryError out of
            # detect() is the defect being pinned.
            assert isinstance(plugin.detect(path, head), bool), plugin.name
        assert peak_rss_mb() - before < 200


# ---------------------------------------------------------------------------
# 7. One broken third-party plugin must not hide the rest
# ---------------------------------------------------------------------------


class TestPluginDiscoveryIsolatesFailures:
    def test_a_broken_entry_point_is_skipped_not_fatal(self, monkeypatch) -> None:
        import importlib.metadata as md

        real = md.entry_points

        class Exploding:
            name = "exploding"
            value = "nowhere:Nothing"
            group = "gpu_extract.plugins"

            def load(self):
                raise RuntimeError("third-party plugin blows up at import time")

        def patched(**kwargs):
            eps = list(real(**kwargs))
            if kwargs.get("group") == "gpu_extract.plugins":
                return [Exploding(), *eps]
            return eps

        monkeypatch.setattr("importlib.metadata.entry_points", patched)
        found = iter_plugins()
        assert len(found) >= 18
        assert "exploding" not in {getattr(p, "name", None) for p in found}

    def test_every_registered_plugin_still_loads(self) -> None:
        names = {p.name for p in iter_plugins()}
        assert len(names) == 18
