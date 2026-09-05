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

#: More load commands than ``macho_host._MAX_LOAD_COMMANDS`` (65536) admits.
#: Written out rather than derived from the constant, so raising the constant
#: makes this test fail instead of making it build a bigger image.
_PADDING_COMMANDS_PAST_THE_CAP = 65552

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


def _logs_from(fn) -> str:  # type: ignore[no-untyped-def]
    """Everything *fn* logs, INFO and above.

    The PyTorch decoder reports a malformed stream at INFO, so a WARNING-only
    sink cannot see the thing under test.
    """
    buf = io.StringIO()
    sink = logger.add(buf, level="INFO", format="{message}")
    try:
        fn()
    finally:
        logger.remove(sink)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Mach-O: the 32-bit section record is 68 bytes, not 72
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload_index", [0, 1, 2, 3])
def test_macho32_walks_section_records_at_the_abi_stride(tmp_path: Path, payload_index: int) -> None:
    """``struct section`` is 16 + 16 + 9 x u32 = 68 bytes.

    The plugin read a tenth u32, so every record after index 0 was four bytes
    late and the drift compounded: index 1 was 4 bytes off, index 3 twelve.
    This asserts the stride through the only thing that can observe it -- the
    plugin finding the GPU section wherever in the table it sits. The old test
    here was ``struct.calcsize`` on this file's own format string, which is
    true of the test and says nothing about the plugin; it passed with the
    72-byte stride in place.
    """
    names = [f"__filler{i}".encode().ljust(16, b"\x00") for i in range(4)]
    names[payload_index] = b"__nv_fatbin".ljust(16, b"\x00")
    image = _macho32_with_sections(FATBIN.read_bytes(), names, payload_index=payload_index)
    path = tmp_path / f"sections_{payload_index}.dylib"
    path.write_bytes(image)

    plugin = MachoHostIngestPlugin()
    assert plugin.detect(path, image[:1024]) is True

    sections = plugin._gpu_sections(path)
    assert [name for name, _off, _size in sections] == ["__nv_fatbin"]
    # A wrong stride does not only lose the record -- it reads the offset and
    # size out of the middle of the neighbouring one, so pin those too.
    _name, offset, size = sections[0]
    assert size == len(FATBIN.read_bytes())
    assert image[offset : offset + size] == FATBIN.read_bytes()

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


def _fat_wrapper_with_slice_at_index(image: bytes, *, nfat: int, index: int) -> bytes:
    """A fat table declaring *nfat* slices, only entry *index* of which is real.

    Every other entry is zeroed, which the bounds check rejects, so the number
    of entries the walk reaches is the only thing that decides whether the
    image is found.
    """
    slice_off = 0x8000
    out = bytearray(struct.pack(">II", 0xCAFEBABE, nfat))
    out += bytes(20 * nfat)
    struct.pack_into(">IIIII", out, 8 + index * 20, 0x01000007, 3, slice_off, len(image), 12)
    out += b"\x00" * (slice_off - len(out))
    out += image
    return bytes(out)


def test_fat_slices_past_the_cap_are_not_walked(tmp_path: Path) -> None:
    """``_MAX_FAT_ARCHS`` must bound the walk, not merely be declared.

    The old test pointed a 0xFFFFFFFF slice count at 4 KB of zeros and asserted
    ``== []``. An *uncapped* walk returns ``[]`` on that input too -- the bounds
    check on each entry produces the empty list, and the cap is never what is
    being observed. Raising ``_MAX_FAT_ARCHS`` to 2**32 left the suite green.

    Here the difference is visible: a real slice sits at index 100, past the
    64-slice cap, and must not be reached.
    """
    thin = DYLIB.read_bytes()
    beyond = tmp_path / "beyond_cap.dylib"
    beyond.write_bytes(_fat_wrapper_with_slice_at_index(thin, nfat=200, index=100))
    assert MachoHostIngestPlugin()._gpu_sections(beyond) == []
    assert list(MachoHostIngestPlugin().extract(beyond)) == []


def test_fat_slices_within_the_cap_are_walked(tmp_path: Path) -> None:
    """The companion the test above needs to mean anything.

    Same builder, same 200-entry table, one real slice -- placed at index 10
    instead of 100. It is found, so the empty result above is the cap doing its
    job rather than the image being unreadable.
    """
    thin = DYLIB.read_bytes()
    within = tmp_path / "within_cap.dylib"
    within.write_bytes(_fat_wrapper_with_slice_at_index(thin, nfat=200, index=10))
    assert [name for name, _off, _size in MachoHostIngestPlugin()._gpu_sections(within)] == ["__nv_fatbin"]
    assert len(list(MachoHostIngestPlugin().extract(within))) == 1


def _macho64_with_padding_load_commands(payload: bytes, sectname: bytes, *, n_padding: int) -> bytes:
    """A 64-bit Mach-O whose GPU segment sits behind *n_padding* load commands.

    The padding commands are eight bytes each and carry a command id the
    plugin ignores, so the only thing they cost is an iteration of the walk.
    """
    hdr_fmt, seg_fmt, sec_fmt = "<IIIIIIII", "<II16sQQQQIIII", "<16s16sQQIIIIIIII"
    hdr_size = struct.calcsize(hdr_fmt)
    pad = struct.pack("<II", 0x99, 8) * n_padding
    seg_cmdsize = struct.calcsize(seg_fmt) + struct.calcsize(sec_fmt)
    cmdsize_total = len(pad) + seg_cmdsize
    data_off = (hdr_size + cmdsize_total + 0xF) & ~0xF
    segname = b"__NVIDIA".ljust(16, b"\x00")
    seg = struct.pack(seg_fmt, 0x19, seg_cmdsize, segname, 0, len(payload), data_off, len(payload), 7, 7, 1, 0)
    sec = struct.pack(sec_fmt, sectname, segname, 0, len(payload), data_off, 4, 0, 0, 0, 0, 0, 0)
    header = struct.pack(hdr_fmt, 0xFEEDFACF, 0x01000007, 3, 6, n_padding + 1, cmdsize_total, 1, 0)
    body = header + pad + seg + sec
    return body + b"\x00" * (data_off - len(body)) + payload


def test_load_commands_past_the_cap_are_not_walked(tmp_path: Path) -> None:
    """``_MAX_LOAD_COMMANDS`` must bound the walk, not merely be declared.

    ``ncmds`` is a 32-bit field, so a header can name four billion commands.
    The walk stops at the end of the buffer regardless, which is why the cap
    could be raised to 2**32 with every test still passing -- nothing built an
    image with more commands than the cap. This one does.
    """
    image = _macho64_with_padding_load_commands(
        FATBIN.read_bytes(), b"__nv_fatbin".ljust(16, b"\x00"), n_padding=_PADDING_COMMANDS_PAST_THE_CAP
    )
    path = tmp_path / "too_many_commands.dylib"
    path.write_bytes(image)
    assert MachoHostIngestPlugin()._gpu_sections(path) == []


def test_load_commands_within_the_cap_are_walked(tmp_path: Path) -> None:
    """Same image, 64 padding commands instead of 65552."""
    image = _macho64_with_padding_load_commands(FATBIN.read_bytes(), b"__nv_fatbin".ljust(16, b"\x00"), n_padding=64)
    path = tmp_path / "few_commands.dylib"
    path.write_bytes(image)
    assert [name for name, _off, _size in MachoHostIngestPlugin()._gpu_sections(path)] == ["__nv_fatbin"]
    assert len(list(MachoHostIngestPlugin().extract(path))) == 1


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
    """A stream that stops mid-opcode is reported, not raised.

    ``== []`` alone could not see this: the plugin yields no blobs on every
    input, so the assertion held whether the decoder swallowed the failure,
    logged it, or was never called. The log line is the observable.
    """
    import pickle

    stream = pickle.dumps({"weight": [1.0, 2.0]}, protocol=2)
    path = _checkpoint(tmp_path / "truncated.pt", stream[: len(stream) // 2])

    blobs: list = []
    logged = _logs_from(lambda: blobs.extend(PyTorchIngestPlugin().extract(path)))
    assert blobs == []
    assert "not a decodable pickle stream" in logged, logged
    assert "RCE chains" not in logged, logged


def test_pytorch_keeps_the_opcodes_decoded_before_a_truncation(tmp_path: Path) -> None:
    """ "As far as it goes" means the partial decode is kept, not discarded.

    A REDUCE chain with only its final STOP missing still contains a REDUCE
    chain. Reporting nothing because the stream ended badly would let a
    truncated checkpoint hide the very thing the scan is for.
    """
    import pickle

    class _Callable:
        def __reduce__(self) -> tuple:  # type: ignore[type-arg]
            return (eval, ("1+1",))

    stream = pickle.dumps(_Callable(), protocol=2)
    assert stream.endswith(b"."), "STOP is the byte being removed"
    path = _checkpoint(tmp_path / "truncated_evil.pt", stream[:-1])

    logged = _logs_from(lambda: list(PyTorchIngestPlugin().extract(path)))
    assert "not a decodable pickle stream" in logged, logged
    assert "RCE chains" in logged, logged
    assert "GLOBAL" in logged and "REDUCE" in logged, logged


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


def _plausible_firmware(size: int = 8192) -> bytes:
    """Bytes that could be compiled microcontroller code.

    These tests are about what the blob is *labelled*, not about detection, and
    they used ``b"\x00" * 8192`` as a stand-in payload.  That stopped working
    when the plugin learned to refuse input that is demonstrably not firmware
    -- a run of zeros being the clearest case, and one it used to claim as
    ``fuc5``.  The payload needs to be plausible for the labelling assertions
    to be reached; deterministic so the test does not flake.
    """
    return bytes((i * 37 + (i >> 3) * 11) & 0xFF for i in range(size))


def test_falcon_still_extracts_a_normal_blob(tmp_path: Path) -> None:
    path = tmp_path / "gsp_ga102.bin"
    path.write_bytes(_plausible_firmware())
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
    path.write_bytes(_plausible_firmware())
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
