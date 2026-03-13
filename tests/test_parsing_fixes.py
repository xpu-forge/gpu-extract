# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regressions for parsing and reporting bugs in the host-container and
record-only plugins.

Each test here pins one defect that was reproducible on real input:

* the 32-bit Mach-O ``struct section`` read at a 72-byte stride when the ABI
  says 68, which hid every section after the first;
* universal (fat) Mach-O images advertised in ``supported_magic_bytes`` and
  then parsed as though the fat header were a Mach-O header;
* section-name prefixes longer than the 16-byte ``sectname`` field, which can
  never match;
* a ``logger.debug`` call that raised ``IndexError`` on a one- to three-byte
  section -- visible only with a DEBUG sink installed, which is loguru's
  default and which a harness calling ``logger.remove()`` destroys;
* big-endian SPIR-V string literals read in file-byte order;
* a quadratic ``.target`` / ``.version`` scan in the PTX plugin;
* a PyTorch "RCE opcode" warning that was a byte-substring test, so it fired
  on data and stayed silent on a real pickle;
* a Falcon size ceiling that only logged;
* dead code and a self-contradicting magic table in the TensorRT plugin.

It also pins the two package conventions those plugins were breaking:
``extraction_method`` names the plugin that produced the blob, and ``vendor``
is the silicon vendor.
"""

from __future__ import annotations

import io
import struct
import time
import zipfile
from pathlib import Path

import pytest
from loguru import logger

from gpu_extract.plugins.falcon import _MAX_REASONABLE_SIZE, FalconIngestPlugin
from gpu_extract.plugins.macho_host import _GPU_SECTION_PREFIXES, MachoHostIngestPlugin, _is_gpu_section
from gpu_extract.plugins.pe_host import PeHostIngestPlugin
from gpu_extract.plugins.ptx import _TARGET_RE, _VERSION_RE, PtxIngestPlugin
from gpu_extract.plugins.pytorch import PyTorchIngestPlugin
from gpu_extract.plugins.spirv import SpirvIngestPlugin
from gpu_extract.plugins.tensorrt import _KNOWN_MAGICS, TensorRTIngestPlugin

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DYLIB = FIXTURES / "macho" / "minimal_with_fatbin.dylib"
DLL = FIXTURES / "pe" / "minimal_with_fatbin.dll"
FATBIN = FIXTURES / "cubins" / "saxpy.fatbin"


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

_MACHO32_HDR = "<IIIIIII"
_MACHO32_SEG = "<II16sIIIIIIII"
_MACHO32_SEC = "<16s16sIIIIIIIII"  # struct section: 16 + 16 + 9 x u32 = 68


def _macho32_with_sections(payload: bytes, names: list[bytes], payload_index: int) -> bytes:
    """A 32-bit Mach-O whose section *payload_index* holds *payload*."""
    hdr_size = struct.calcsize(_MACHO32_HDR)
    seg_size = struct.calcsize(_MACHO32_SEG)
    sec_size = struct.calcsize(_MACHO32_SEC)
    cmdsize = seg_size + len(names) * sec_size
    data_off = (hdr_size + cmdsize + 0xF) & ~0xF
    segname = b"__NVIDIA".ljust(16, b"\x00")

    seg = struct.pack(_MACHO32_SEG, 1, cmdsize, segname, 0, len(payload), data_off, len(payload), 7, 7, len(names), 0)
    secs = b""
    for idx, name in enumerate(names):
        if idx == payload_index:
            secs += struct.pack(_MACHO32_SEC, name, segname, 0, len(payload), data_off, 4, 0, 0, 0, 0, 0)
        else:
            secs += struct.pack(_MACHO32_SEC, name, segname, 0, 0, data_off, 0, 0, 0, 0, 0, 0)
    header = struct.pack(_MACHO32_HDR, 0xFEEDFACE, 7, 3, 6, 1, cmdsize, 1)
    body = header + seg + secs
    return body + b"\x00" * (data_off - len(body)) + payload


def _macho64_with_section(payload: bytes, sectname: bytes) -> bytes:
    """A 64-bit Mach-O with a single named section holding *payload*."""
    hdr_fmt, seg_fmt, sec_fmt = "<IIIIIIII", "<II16sQQQQIIII", "<16s16sQQIIIIIIII"
    hdr_size = struct.calcsize(hdr_fmt)
    cmdsize = struct.calcsize(seg_fmt) + struct.calcsize(sec_fmt)
    data_off = (hdr_size + cmdsize + 0xF) & ~0xF
    segname = b"__NVIDIA".ljust(16, b"\x00")
    seg = struct.pack(seg_fmt, 0x19, cmdsize, segname, 0, len(payload), data_off, len(payload), 7, 7, 1, 0)
    sec = struct.pack(sec_fmt, sectname, segname, 0, len(payload), data_off, 4, 0, 0, 0, 0, 0, 0)
    header = struct.pack(hdr_fmt, 0xFEEDFACF, 0x01000007, 3, 6, 1, cmdsize, 1, 0)
    body = header + seg + sec
    return body + b"\x00" * (data_off - len(body)) + payload


def _fat_wrapper(slices: list[bytes], *, offsets: list[int] | None = None) -> bytes:
    """A big-endian FAT_MAGIC wrapper around complete thin images."""
    table_end = 8 + 20 * len(slices)
    if offsets is None:
        offsets = []
        cursor = (table_end + 0xFFF) & ~0xFFF
        for image in slices:
            offsets.append(cursor)
            cursor = (cursor + len(image) + 0xFFF) & ~0xFFF
    out = bytearray(struct.pack(">II", 0xCAFEBABE, len(slices)))
    for image, offset in zip(slices, offsets):
        out += struct.pack(">IIIII", 0x01000007, 3, offset, len(image), 12)
    for image, offset in zip(slices, offsets):
        if offset + len(image) > len(out):
            out += b"\x00" * (offset + len(image) - len(out))
        out[offset : offset + len(image)] = image
    return bytes(out)


def _spirv_module(name: bytes, *, big_endian: bool) -> bytes:
    """A SPIR-V module with one OpEntryPoint, packed four chars per word."""
    e = ">" if big_endian else "<"
    out = struct.pack(f"{e}5I", 0x07230203, 0x00010300, 0, 10, 0)
    padded = name + b"\x00" * (4 - len(name) % 4 if len(name) % 4 else 4)
    word_count = 3 + len(padded) // 4 + 1
    out += struct.pack(f"{e}3I", (word_count << 16) | 15, 5, 1)
    for i in range(0, len(padded), 4):
        out += struct.pack(f"{e}I", int.from_bytes(padded[i : i + 4], "little"))
    return out + struct.pack(f"{e}I", 2)


def _checkpoint(path: Path, pickle_bytes: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/data.pkl", pickle_bytes)
    return path


def _warnings_from(fn) -> str:  # type: ignore[no-untyped-def]
    """Run *fn* with a WARNING sink attached and return what it logged."""
    buf = io.StringIO()
    sink = logger.add(buf, level="WARNING", format="{message}")
    try:
        fn()
    finally:
        logger.remove(sink)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Mach-O: the 32-bit section record is 68 bytes, not 72
# ---------------------------------------------------------------------------


def test_macho32_section_record_is_the_abi_size() -> None:
    """``struct section`` is 16 + 16 + 9 x u32. A tenth u32 shifts every
    record after the first by four bytes."""
    assert struct.calcsize(_MACHO32_SEC) == 68


def test_macho32_finds_a_gpu_section_that_is_not_the_first(tmp_path: Path) -> None:
    """At a 72-byte stride this image yielded nothing at all."""
    image = _macho32_with_sections(
        FATBIN.read_bytes(),
        [b"__filler".ljust(16, b"\x00"), b"__nv_fatbin".ljust(16, b"\x00")],
        payload_index=1,
    )
    path = tmp_path / "two_sections.dylib"
    path.write_bytes(image)

    plugin = MachoHostIngestPlugin()
    assert plugin.detect(path, image[:1024]) is True
    blobs = list(plugin.extract(path))
    assert len(blobs) == 1
    assert blobs[0].vendor == "nvidia"


def test_macho32_does_not_emit_a_section_whose_name_only_matches_when_shifted(tmp_path: Path) -> None:
    """The real name is not a GPU section; only a four-byte-late read makes it
    look like one, and that read used to hand back arbitrary file bytes."""
    image = _macho32_with_sections(
        b"HOST-BYTES" * 64,
        [
            b"__filler0".ljust(16, b"\x00"),
            b"jnk\x00__compute\x00\x00\x00",  # bytes 4.. spell "__compute"
            b"__filler2".ljust(16, b"\x00"),
        ],
        payload_index=1,
    )
    path = tmp_path / "shifted.dylib"
    path.write_bytes(image)

    assert MachoHostIngestPlugin()._gpu_sections(path) == []
    assert list(MachoHostIngestPlugin().extract(path)) == []


# ---------------------------------------------------------------------------
# Mach-O: universal (fat) images
# ---------------------------------------------------------------------------


def test_fat_wrapper_yields_what_the_thin_image_yields(tmp_path: Path) -> None:
    """A universal binary is the norm on Apple Silicon; it used to yield
    nothing because the fat header was parsed as a Mach-O header."""
    thin = DYLIB.read_bytes()
    fat_path = tmp_path / "universal.dylib"
    fat_path.write_bytes(_fat_wrapper([thin]))

    plugin = MachoHostIngestPlugin()
    assert plugin.detect(fat_path, fat_path.read_bytes()[:1024]) is True

    thin_blobs = list(plugin.extract(DYLIB))
    fat_blobs = list(plugin.extract(fat_path))
    assert len(fat_blobs) == len(thin_blobs) == 1
    # Section offsets inside a slice are slice-relative; if they were not
    # rebased onto the file the bytes would differ.
    assert fat_blobs[0].blob_id == thin_blobs[0].blob_id


def test_fat_wrapper_walks_every_slice(tmp_path: Path) -> None:
    thin = DYLIB.read_bytes()
    other = _macho64_with_section(FATBIN.read_bytes(), b"__hip_fatbin".ljust(16, b"\x00"))
    path = tmp_path / "two_slices.dylib"
    path.write_bytes(_fat_wrapper([thin, other]))

    sections = MachoHostIngestPlugin()._gpu_sections(path)
    assert [name for name, _off, _size in sections] == ["__nv_fatbin", "__hip_fatbin"]
    # Both offsets are file-absolute and past the fat table.
    assert all(off > 8 + 2 * 20 for _name, off, _size in sections)


def test_fat_slice_pointing_outside_the_file_is_refused(tmp_path: Path) -> None:
    """``fat_arch.offset`` comes out of the file, so it is bounded."""
    thin = DYLIB.read_bytes()
    path = tmp_path / "oob.dylib"
    body = bytearray(_fat_wrapper([thin]))
    struct.pack_into(">I", body, 8 + 8, 1 << 30)  # fat_arch[0].offset
    path.write_bytes(bytes(body))

    assert _warnings_from(lambda: MachoHostIngestPlugin()._gpu_sections(path))
    assert MachoHostIngestPlugin()._gpu_sections(path) == []
    assert list(MachoHostIngestPlugin().extract(path)) == []


def test_fat_slices_claiming_the_same_bytes_are_refused(tmp_path: Path) -> None:
    """Every entry aimed at one slice is how one file becomes a multiple of
    itself."""
    thin = DYLIB.read_bytes()
    path = tmp_path / "overlap.dylib"
    path.write_bytes(_fat_wrapper([thin, thin], offsets=[0x1000, 0x1000]))

    sections = MachoHostIngestPlugin()._gpu_sections(path)
    assert len(sections) == 1  # the second claim overlaps the first and is dropped


def test_fat_cigam_wrapper_is_walked_too(tmp_path: Path) -> None:
    """FAT_CIGAM is the same table with little-endian fields."""
    thin = DYLIB.read_bytes()
    offset = 0x1000
    body = bytearray(struct.pack("<II", 0xCAFEBABE, 1) + struct.pack("<IIIII", 0x01000007, 3, offset, len(thin), 12))
    body += b"\x00" * (offset - len(body))
    body += thin
    path = tmp_path / "cigam.dylib"
    path.write_bytes(bytes(body))
    assert len(list(MachoHostIngestPlugin().extract(path))) == 1


def test_java_class_file_is_not_mistaken_for_a_universal_binary(tmp_path: Path) -> None:
    """A .class file opens with the same 0xCAFEBABE. Its version words read as
    a slice count whose entries point nowhere inside the file."""
    path = tmp_path / "Foo.class"
    path.write_bytes(b"\xca\xfe\xba\xbe\x00\x00\x00\x34" + b"\x01" * 2000)
    assert MachoHostIngestPlugin().detect(path, path.read_bytes()[:1024]) is False


def test_fat_header_with_an_absurd_slice_count_is_capped(tmp_path: Path) -> None:
    path = tmp_path / "many.dylib"
    path.write_bytes(struct.pack(">II", 0xCAFEBABE, 0xFFFFFFFF) + b"\x00" * 4096)
    assert MachoHostIngestPlugin()._gpu_sections(path) == []


# ---------------------------------------------------------------------------
# Mach-O: section names that fit the 16-byte field
# ---------------------------------------------------------------------------


def test_gpu_section_prefixes_include_the_16_byte_truncations() -> None:
    """A prefix longer than ``sectname`` can never match; the truncation can."""
    for full in ("__nvFatBinSegment", "__hipFatBinSegment"):
        assert len(full) > 16
        assert full[:16] in _GPU_SECTION_PREFIXES
        assert _is_gpu_section(full[:16])


def test_macho_matches_a_truncated_fatbin_segment_name(tmp_path: Path) -> None:
    image = _macho64_with_section(FATBIN.read_bytes(), b"__nvFatBinSegment"[:16])
    path = tmp_path / "truncated_name.dylib"
    path.write_bytes(image)
    assert len(list(MachoHostIngestPlugin().extract(path))) == 1


# ---------------------------------------------------------------------------
# The debug log that raised on a 1-3 byte section
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_bytes", [1, 2, 3])
def test_macho_short_section_does_not_raise_from_the_debug_log(tmp_path: Path, n_bytes: int) -> None:
    """loguru formats the message before any handler's ``catch=`` applies, so
    the four ``{:02x}`` slots raised ``IndexError`` out of the logging call
    itself. It only shows up with a DEBUG sink -- loguru's default, and
    exactly what a fuzz harness calling ``logger.remove()`` throws away."""
    sections = MachoHostIngestPlugin()._gpu_sections(DYLIB)
    assert sections, "fixture should carry a GPU section"
    _name, offset, _size = sections[0]
    path = tmp_path / "short.dylib"
    path.write_bytes(DYLIB.read_bytes()[: offset + n_bytes])

    sink = logger.add(io.StringIO(), level="DEBUG")
    try:
        assert list(MachoHostIngestPlugin().extract(path)) == []
    finally:
        logger.remove(sink)


@pytest.mark.parametrize("n_bytes", [1, 2, 3])
def test_pe_short_section_does_not_raise_from_the_debug_log(tmp_path: Path, n_bytes: int) -> None:
    pytest.importorskip("pefile")
    plugin = PeHostIngestPlugin()
    pe = plugin._load_pe_headers(DLL)
    offset = min(int(sec.PointerToRawData) for sec in pe.sections if plugin._section_name(sec).startswith(".nv_fatb"))
    path = tmp_path / "short.dll"
    path.write_bytes(DLL.read_bytes()[: offset + n_bytes])

    sink = logger.add(io.StringIO(), level="DEBUG")
    try:
        assert list(plugin.extract(path)) == []
    finally:
        logger.remove(sink)


# ---------------------------------------------------------------------------
# SPIR-V string literals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("big_endian", [False, True])
def test_spirv_entry_point_name_survives_either_endianness(tmp_path: Path, big_endian: bool) -> None:
    """A literal is packed four chars per word, first char in the low byte, so
    a big-endian module's file bytes are reversed within each word. Slicing
    them raw read ``my_kernel`` as ``k_ymenre``."""
    path = tmp_path / ("be.spv" if big_endian else "le.spv")
    path.write_bytes(_spirv_module(b"my_kernel", big_endian=big_endian))
    blob = next(iter(SpirvIngestPlugin().extract(path)))
    assert blob.container_metadata["entries"] == ["my_kernel"]
    assert blob.container_metadata["spirv_endian"] == ("big" if big_endian else "little")


# ---------------------------------------------------------------------------
# PTX directive scanning
# ---------------------------------------------------------------------------


def test_ptx_directive_scan_is_linear_in_newlines() -> None:
    """``^\\s*`` under MULTILINE re-scanned the blank run after every line
    start: 128 KiB of newlines took 14.5 s, so this input took minutes."""
    text = "\n" * (512 * 1024)
    start = time.perf_counter()
    assert _TARGET_RE.search(text) is None
    assert _VERSION_RE.search(text) is None
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize(
    "source, expected",
    [
        (".version 7.8\n.target sm_80\n", ("sm_80", "7.8")),
        ("\n\n  .version 8.0\n\t.target sm_90a,debug\n", ("sm_90a", "8.0")),
        ("// comment\n.version 6.5\n .target sm_35\n", ("sm_35", "6.5")),
    ],
)
def test_ptx_directives_still_parse(source: str, expected: tuple[str, str]) -> None:
    target, version, _entries = PtxIngestPlugin._parse(source)
    assert (target, version) == expected


# ---------------------------------------------------------------------------
# PyTorch pickle-opcode scanning
# ---------------------------------------------------------------------------


def test_pytorch_does_not_warn_on_bytes_that_are_not_a_pickle(tmp_path: Path) -> None:
    """``bytes(range(256))`` holds no pickle stream at all, and the
    byte-substring test warned about it anyway."""
    path = _checkpoint(tmp_path / "noise.pt", bytes(range(256)))
    assert "RCE chains" not in _warnings_from(lambda: list(PyTorchIngestPlugin().extract(path)))


def test_pytorch_does_not_warn_on_a_benign_pickle(tmp_path: Path) -> None:
    import pickle

    path = _checkpoint(tmp_path / "clean.pt", pickle.dumps({"weight": [1.0, 2.0]}, protocol=2))
    assert "RCE chains" not in _warnings_from(lambda: list(PyTorchIngestPlugin().extract(path)))


def test_pytorch_warns_on_a_real_reduce_chain(tmp_path: Path) -> None:
    import pickle

    class _Callable:
        def __reduce__(self) -> tuple:  # type: ignore[type-arg]
            return (eval, ("1+1",))

    path = _checkpoint(tmp_path / "evil.pt", pickle.dumps(_Callable(), protocol=2))
    warned = _warnings_from(lambda: list(PyTorchIngestPlugin().extract(path)))
    assert "RCE chains" in warned
    assert "REDUCE" in warned and "GLOBAL" in warned


def test_pytorch_truncated_pickle_does_not_escape(tmp_path: Path) -> None:
    """A stream that stops mid-opcode is decoded as far as it goes."""
    import pickle

    stream = pickle.dumps({"weight": [1.0, 2.0]}, protocol=2)
    path = _checkpoint(tmp_path / "truncated.pt", stream[: len(stream) // 2])
    assert list(PyTorchIngestPlugin().extract(path)) == []


# ---------------------------------------------------------------------------
# Falcon
# ---------------------------------------------------------------------------


def test_falcon_refuses_a_file_over_the_ceiling(tmp_path: Path) -> None:
    """The constant is named ``_MAX_REASONABLE_SIZE``; it used to log and then
    read and emit the file anyway."""
    path = tmp_path / "gsp_huge.bin"
    with path.open("wb") as fh:
        fh.truncate(_MAX_REASONABLE_SIZE + 1)
    blobs: list = []
    text = _warnings_from(lambda: blobs.extend(FalconIngestPlugin().extract(path)))
    assert blobs == []
    assert "ceiling" in text


def test_falcon_still_extracts_a_normal_blob(tmp_path: Path) -> None:
    path = tmp_path / "gsp_ga102.bin"
    path.write_bytes(b"\x00" * 8192)
    blob = next(iter(FalconIngestPlugin().extract(path)))
    assert blob.container_format == "falcon_fuc_raw"
    assert blob.target_arch == "fuc5"


# ---------------------------------------------------------------------------
# TensorRT
# ---------------------------------------------------------------------------


def test_tensorrt_has_no_dead_helper() -> None:
    import gpu_extract.plugins.tensorrt as trt

    assert not hasattr(trt, "_quick_uint32_le")
    assert not hasattr(trt, "struct"), "struct was imported only for the dead helper"


def test_tensorrt_magic_table_matches_its_documentation() -> None:
    """``ptrt`` was documented and absent; ``trt\\x00`` was present and
    undocumented; the v9 form is a superstring of ``ftrt`` and so could never
    be the deciding match."""
    assert _KNOWN_MAGICS == [b"ftrt", b"ptrt", b"\xef\xbe\xad\xde"]
    for magic in _KNOWN_MAGICS:
        assert not any(other != magic and other in magic for other in _KNOWN_MAGICS)


# ---------------------------------------------------------------------------
# Package conventions
# ---------------------------------------------------------------------------


def test_macho_blob_is_attributed_to_the_macho_plugin() -> None:
    blob = next(iter(MachoHostIngestPlugin().extract(DYLIB)))
    assert blob.extraction_method == MachoHostIngestPlugin.name
    assert blob.container_metadata["extraction_variant"] == "fatbin"


def test_pe_blob_is_attributed_to_the_pe_plugin() -> None:
    pytest.importorskip("pefile")
    blob = next(iter(PeHostIngestPlugin().extract(DLL)))
    assert blob.extraction_method == PeHostIngestPlugin.name
    assert blob.container_metadata["extraction_variant"] == "fatbin"


def test_falcon_blob_names_the_plugin_and_the_silicon_vendor(tmp_path: Path) -> None:
    """Falcon is a microcontroller on NVIDIA silicon; the core it is stays in
    ``container_format`` / ``target_arch``, which already carry it."""
    path = tmp_path / "gsp_ga102.bin"
    path.write_bytes(b"\x00" * 8192)
    blob = next(iter(FalconIngestPlugin().extract(path)))
    assert blob.vendor == "nvidia"
    assert blob.extraction_method == FalconIngestPlugin.name
    assert blob.container_metadata["extraction_variant"] == "falcon_raw"


def test_tensorrt_blob_names_the_plugin(tmp_path: Path) -> None:
    path = tmp_path / "model.engine"
    path.write_bytes(b"ftrt" + b"\x00" * 64 + b"TensorRT 8.6.1\x00" + b"sm_80\x00")
    blob = next(iter(TensorRTIngestPlugin().extract(path)))
    assert blob.vendor == "nvidia"
    assert blob.extraction_method == TensorRTIngestPlugin.name
    assert blob.container_metadata["extraction_variant"] == "tensorrt_header_parse"
