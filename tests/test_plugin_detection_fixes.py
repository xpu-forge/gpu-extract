# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regressions for the detection and architecture-identification defects.

Every test here pins a case that used to come out wrong:

* ``onnx.detect`` claimed any file whose first byte was one of seven
  protobuf tags, and every ``*.onnx`` name unconditionally.
* ``amd_offload.detect`` looked for ``.hip_fatbin`` in the first kilobyte,
  where ELF never puts a section name, so no plugin detected a real ROCm
  host binary.
* ``host_elf`` knew only NVIDIA sections while its PE and Mach-O siblings
  knew four vendors.
* ``ze_binary`` read the product family out of ``e_flags``, which does not
  hold one, and answered ``"Gen9"`` for every real zebin.
* ``amd_offload`` ran ``str.strip(":+")`` over an AMDGPU target id.
* ``nvgi.detect`` required its magic at offset 0, which a dumped VBIOS
  never has.
* ``ze_binary`` advertised ``.spv``, which its own ``detect`` could not
  accept.

The builders here place the section-name string table *after* the section
payloads on purpose: that is where a linker puts it, and putting it there
is what makes the head-scanning bugs reproducible.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from gpu_extract.plugins.amd_offload import AmdOffloadIngestPlugin, _split_target_id
from gpu_extract.plugins.gsp import GspRiscvIngestPlugin
from gpu_extract.plugins.host_elf import GPU_SECTION_PREFIXES, HostElfIngestPlugin
from gpu_extract.plugins.nvgi import NvgiVbiosIngestPlugin
from gpu_extract.plugins.onnx import OnnxIngestPlugin
from gpu_extract.plugins.ze_binary import ZeBinaryIngestPlugin, _arch_from_gmd_id, _split_gmd_id

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


#: A real ROCm-built HIP host binary: an x86-64 ELF carrying ``.hip_fatbin``
#: and ``.hipFatBinSegment``, with the section names 23 KB into the file.
#:
#: This lived outside the repository, so the test below skipped in CI -- and it
#: is the regression test for the defect that started all of this, a genuine
#: ROCm binary that no plugin detected. It is 26 KB, well inside the 500 KB
#: pre-commit ceiling, and is now committed.
REAL_HIP_HOST_ELF = FIXTURES / "host_elf" / "hip_fat_binary"


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def build_host_elf(sections: list[tuple[str, bytes]], *, e_machine: int = 62, pad_to: int = 4096) -> bytes:
    """Assemble a 64-bit LE host ELF carrying the named sections.

    Payloads go first and are padded out to *pad_to* bytes so the
    ``.shstrtab`` holding the section names lands well past the kilobyte a
    ``detect`` implementation is handed -- exactly as a linker lays it out,
    and the reason a section-name substring search over ``content_head``
    can never work.
    """
    names = [name for name, _ in sections]
    strtab = bytearray(b"\x00")
    name_offset: dict[str, int] = {}
    for name in [*names, ".shstrtab"]:
        name_offset[name] = len(strtab)
        strtab += name.encode("ascii") + b"\x00"

    body = bytearray()
    placed: list[tuple[str, int, int]] = []
    for name, payload in sections:
        placed.append((name, 64 + len(body), len(payload)))
        body += payload
    if len(body) < pad_to:
        body += b"\x00" * (pad_to - len(body))

    strtab_offset = 64 + len(body)
    body += strtab

    shoff = 64 + len(body)
    header = bytearray(64)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # ELFCLASS64
    header[5] = 1  # ELFDATA2LSB
    header[6] = 1  # EV_CURRENT
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        header,
        16,
        2,  # e_type: ET_EXEC
        e_machine,
        1,  # e_version
        0,  # e_entry
        0,  # e_phoff
        shoff,
        0,  # e_flags
        64,  # e_ehsize
        0,
        0,
        64,  # e_shentsize
        len(sections) + 2,  # NULL + payload sections + .shstrtab
        len(sections) + 1,  # e_shstrndx
    )

    def shdr(name_idx: int, sh_type: int, offset: int, size: int) -> bytes:
        return struct.pack("<IIQQQQIIQQ", name_idx, sh_type, 2, 0, offset, size, 0, 0, 8, 0)

    table = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    for name, offset, size in placed:
        table += shdr(name_offset[name], 1, offset, size)  # SHT_PROGBITS
    table += shdr(name_offset[".shstrtab"], 3, strtab_offset, len(strtab))  # SHT_STRTAB

    return bytes(header) + bytes(body) + table


def build_clang_offload_bundle(entries: list[tuple[str, bytes]]) -> bytes:
    """Assemble a ``__CLANG_OFFLOAD_BUNDLE__`` -- what a ``.hip_fatbin`` holds."""
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    header_size = len(magic) + 8 + sum(24 + len(triple) for triple, _ in entries)

    out = bytearray(magic)
    out += struct.pack("<Q", len(entries))
    data_offset = header_size
    payload = bytearray()
    for triple, blob in entries:
        out += struct.pack("<QQQ", data_offset, len(blob), len(triple))
        out += triple.encode("ascii")
        payload += blob
        data_offset += len(blob)
    return bytes(out) + bytes(payload)


def build_amd_code_object(mach: int) -> bytes:
    """A minimal AMDGPU code object whose e_flags name *mach*."""
    header = bytearray(64)
    header[0:4] = b"\x7fELF"
    header[4] = 2
    header[5] = 1
    header[6] = 1
    header[7] = 64  # ELFOSABI_AMDGPU_HSA
    struct.pack_into("<HHIQQQIHHHHHH", header, 16, 2, 224, 1, 0, 0, 0, mach, 64, 0, 0, 64, 0, 0)
    return bytes(header) + b"\x00" * 192


def encode_varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def build_model_proto(ir_version: int = 8, producer: str = "pytorch") -> bytes:
    """A ``ModelProto`` prefix: ir_version, producer_name and a graph field."""
    name = producer.encode()
    graph = b"\x00" * 256
    return (
        b"\x08"
        + encode_varint(ir_version)
        + b"\x12"
        + encode_varint(len(name))
        + name
        + b"\x3a"
        + encode_varint(len(graph))
        + graph
    )


def build_safetensors(header_len_low_byte: int) -> bytes:
    """A valid safetensors file whose 8-byte header length starts with a byte.

    Roughly one header in 37 ends in ``0x08``, which used to be enough for
    ``onnx.detect`` to claim the file.
    """
    header = json.dumps({"w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}}).encode()
    header += b" " * ((header_len_low_byte - len(header)) % 256)
    assert len(header) % 256 == header_len_low_byte
    return struct.pack("<Q", len(header)) + header + b"\x00" * 64


def head_of(path: Path, n: int = 1024) -> bytes:
    with path.open("rb") as fh:
        return fh.read(n)


# ---------------------------------------------------------------------------
# 1. onnx.detect no longer claims files it has no business claiming
# ---------------------------------------------------------------------------


class TestOnnxDetection:
    def test_accepts_a_real_model_proto(self, tmp_path: Path) -> None:
        path = tmp_path / "model.onnx"
        path.write_bytes(build_model_proto())
        assert OnnxIngestPlugin().detect(path, head_of(path)) is True

    def test_accepts_a_model_proto_without_the_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "model.bin"
        path.write_bytes(build_model_proto())
        assert OnnxIngestPlugin().detect(path, head_of(path)) is True

    def test_rejects_a_safetensors_header_length_starting_0x08(self, tmp_path: Path) -> None:
        path = tmp_path / "tiny.safetensors"
        path.write_bytes(build_safetensors(0x08))
        assert path.read_bytes()[0] == 0x08, "the collision must actually be reproduced"
        assert OnnxIngestPlugin().detect(path, head_of(path)) is False

    def test_rejects_a_tensorrt_engine_starting_0x08(self, tmp_path: Path) -> None:
        path = tmp_path / "net.engine"
        path.write_bytes(b"\x08\x00\x00\x00" + b"ftrt" + b"\x00" * 8 + b"\xa5" * 240)
        assert OnnxIngestPlugin().detect(path, head_of(path)) is False

    def test_rejects_falcon_firmware_starting_0x08(self, tmp_path: Path) -> None:
        path = tmp_path / "sec2_ga102.bin"
        path.write_bytes(struct.pack("<I", 0x08) + b"\x5a" * 252)
        assert OnnxIngestPlugin().detect(path, head_of(path)) is False

    def test_the_extension_is_no_longer_a_bypass(self, tmp_path: Path) -> None:
        """A real cubin renamed ``cu.onnx`` used to be claimed on the name alone."""
        cubin = (FIXTURES / "cubins" / "saxpy_sm80.cubin").read_bytes()
        path = tmp_path / "cu.onnx"
        path.write_bytes(cubin)
        assert OnnxIngestPlugin().detect(path, head_of(path)) is False

    def test_rejects_an_implausible_ir_version(self, tmp_path: Path) -> None:
        path = tmp_path / "notamodel.onnx"
        path.write_bytes(b"\x08" + encode_varint(9999) + b"\x12\x04abcd" + b"\x00" * 64)
        assert OnnxIngestPlugin().detect(path, head_of(path)) is False

    def test_rejects_a_single_leading_field(self, tmp_path: Path) -> None:
        """One plausible field is what a coincidence produces; two is a model."""
        path = tmp_path / "onefield.onnx"
        path.write_bytes(b"\x08\x08" + b"\x00" * 128)
        assert OnnxIngestPlugin().detect(path, head_of(path)) is False


# ---------------------------------------------------------------------------
# 2. amd_offload.detect finds a HIP host binary
# ---------------------------------------------------------------------------


class TestAmdHostElfDetection:
    def test_detects_a_hip_host_elf_whose_names_are_past_the_head(self, tmp_path: Path) -> None:
        bundle = build_clang_offload_bundle(
            [
                ("host-x86_64-unknown-linux--", b""),
                ("hipv4-amdgcn-amd-amdhsa--gfx1100", build_amd_code_object(0x41)),
            ]
        )
        raw = build_host_elf([(".hip_fatbin", bundle), (".hipFatBinSegment", b"\x00" * 24)])
        path = tmp_path / "hip_app"
        path.write_bytes(raw)

        head = head_of(path)
        assert b".hip_fatbin" not in head, "the section name must be out of reach of a head scan"
        assert AmdOffloadIngestPlugin().detect(path, head) is True

    def test_detects_the_real_rocm_hip_host_binary(self) -> None:
        """The regression: a genuine ROCm x86-64 host ELF was detected by none
        of the eighteen plugins, while ``extract`` on the same file worked.

        This used to skip unless the runner had been pointed at an out-of-tree
        corpus, which meant it never ran in CI -- the one test of the defect
        this whole detection path exists for.

        The detection is what this class is about, and it is what is asserted
        here. Which plugin then *owns* the payload is a separate question,
        settled in ``test_the_real_binary_yields_its_code_objects`` below.
        """
        plugin = AmdOffloadIngestPlugin()
        head = head_of(REAL_HIP_HOST_ELF)
        assert b".hip_fatbin" not in head, "the section name must be out of reach of a head scan"
        assert plugin.detect(REAL_HIP_HOST_ELF, head) is True

    def test_the_real_binary_yields_its_code_objects(self) -> None:
        """Detection without extraction is worth nothing, so assert the bytes.

        The ``.hip_fatbin`` here holds a clang offload bundle, which ``host_elf``
        unpacks; ``amd_offload`` recognises the section and hands the bundle on
        rather than parsing it a second time. Going through the public API
        keeps this test on the guarantee -- the code objects come out, with
        their targets -- rather than on which plugin currently does the work.
        """
        import gpu_extract

        blobs = [b for b in gpu_extract.extract_blobs(REAL_HIP_HOST_ELF) if b.vendor == "amd"]
        assert [b.target_arch for b in blobs] == ["gfx1100", "gfx900"]
        assert all(b.container_format == "amdgpu_co" for b in blobs)
        # No blob may be produced twice by two extractors that both claim the
        # file; that duplication is what the hand-off above exists to prevent.
        assert len({b.blob_id for b in blobs}) == len(blobs)

    def test_still_rejects_a_plain_host_elf(self, tmp_path: Path) -> None:
        path = tmp_path / "plain"
        path.write_bytes(build_host_elf([(".text", b"\x90" * 64)]))
        assert AmdOffloadIngestPlugin().detect(path, head_of(path)) is False

    def test_detect_survives_a_missing_file(self) -> None:
        header = build_host_elf([(".text", b"\x90" * 64)])[:1024]
        assert AmdOffloadIngestPlugin().detect(Path("/nonexistent/host.elf"), header) is False


# ---------------------------------------------------------------------------
# 3. host_elf reaches the same vendors as its PE and Mach-O siblings
# ---------------------------------------------------------------------------


class TestHostElfIsMultiVendor:
    @pytest.mark.parametrize(
        "name",
        [
            ".nv_fatbin",
            "__nv_relfatbin",
            ".hip_fatbin",
            "__hip_fatbin",
            ".omp_offloading",
            ".sycl_offload",
            ".intel.gpu",
        ],
    )
    def test_section_table_covers_every_vendor(self, name: str) -> None:
        assert name in GPU_SECTION_PREFIXES

    def test_extracts_amd_code_from_a_linux_hip_binary(self, tmp_path: Path) -> None:
        bundle = build_clang_offload_bundle(
            [
                ("host-x86_64-unknown-linux--", b""),
                ("hipv4-amdgcn-amd-amdhsa--gfx1100", build_amd_code_object(0x41)),
                ("hipv4-amdgcn-amd-amdhsa--gfx90a", build_amd_code_object(0x3F)),
            ]
        )
        path = tmp_path / "hip_app"
        path.write_bytes(build_host_elf([(".hip_fatbin", bundle)]))

        plugin = HostElfIngestPlugin()
        assert plugin.detect(path, head_of(path)) is True
        blobs = list(plugin.extract(path))
        assert [b.target_arch for b in blobs] == ["gfx1100", "gfx90a"]
        assert all(b.vendor == "amd" for b in blobs)

    def test_extraction_method_names_this_plugin(self, tmp_path: Path) -> None:
        """``extraction_method`` is "which plugin produced this"; the delegate
        that parsed the inner container goes in ``container_metadata``."""
        bundle = build_clang_offload_bundle([("hipv4-amdgcn-amd-amdhsa--gfx1100", build_amd_code_object(0x41))])
        path = tmp_path / "hip_app"
        path.write_bytes(build_host_elf([(".hip_fatbin", bundle)]))

        blobs = list(HostElfIngestPlugin().extract(path))
        assert blobs
        for blob in blobs:
            assert blob.extraction_method == "host_elf"
            assert blob.container_metadata["extraction_variant"] == "amd_clang_bundle"


# ---------------------------------------------------------------------------
# 4. ze_binary reads the architecture out of .note.intelgt.compat
# ---------------------------------------------------------------------------


class TestZeBinaryArchitecture:
    EXPECTED = {
        "saxpy_tgllp.bin": "Gen12",
        "relu_forward_dg2.bin": "XeHPG",
        "gemm_naive_mtl.bin": "XeLPG",
        "saxpy_minimal_synthetic.bin": "unknown",
    }

    @pytest.mark.parametrize("name, expected", sorted(EXPECTED.items()))
    def test_real_zebins_report_their_own_architecture(self, name: str, expected: str) -> None:
        path = FIXTURES / "ze_binaries" / name
        blobs = list(ZeBinaryIngestPlugin().extract(path))
        assert len(blobs) == 1
        assert blobs[0].target_arch == expected

    @pytest.mark.parametrize("name", ["saxpy_tgllp.bin", "relu_forward_dg2.bin", "gemm_naive_mtl.bin"])
    def test_the_note_is_what_answers_not_e_flags(self, name: str) -> None:
        """Every IGC zebin carries ``e_flags == 0``; the old table turned that
        into a confident "Gen9"."""
        blob = next(iter(ZeBinaryIngestPlugin().extract(FIXTURES / "ze_binaries" / name)))
        assert blob.container_metadata["e_flags"] == 0
        assert blob.container_metadata["intelgt_note"]["product_config"] != 0
        assert blob.target_arch != "Gen9"

    def test_product_config_separates_meteor_lake_from_dg2(self) -> None:
        """Both report ``IGFX_XE_HPG_CORE``; only the GMD id tells them apart."""
        dg2 = next(iter(ZeBinaryIngestPlugin().extract(FIXTURES / "ze_binaries" / "relu_forward_dg2.bin")))
        mtl = next(iter(ZeBinaryIngestPlugin().extract(FIXTURES / "ze_binaries" / "gemm_naive_mtl.bin")))
        assert dg2.container_metadata["intelgt_note"]["gfxcore_family"] == 0x0C07
        assert mtl.container_metadata["intelgt_note"]["gfxcore_family"] == 0x0C07
        assert dg2.container_metadata["intelgt_note"]["product_config_gmd"] == "12.55.8"
        assert mtl.container_metadata["intelgt_note"]["product_config_gmd"] == "12.70.4"
        assert (dg2.target_arch, mtl.target_arch) == ("XeHPG", "XeLPG")

    @pytest.mark.parametrize(
        "product_config, expected",
        [
            (50331648, "Gen12"),  # 12.0.0  Tiger Lake
            (51232776, "XeHPG"),  # 12.55.8 DG2
            (51478532, "XeLPG"),  # 12.70.4 Meteor Lake
        ],
    )
    def test_gmd_id_decoding(self, product_config: int, expected: str) -> None:
        assert _arch_from_gmd_id(product_config) == expected

    def test_gmd_id_split(self) -> None:
        assert _split_gmd_id(51478532) == (12, 70, 4)

    def test_a_zebin_with_no_note_and_no_flags_is_unknown(self, tmp_path: Path) -> None:
        """ "Unknown" is the honest answer; ``e_flags`` never held a family."""
        path = tmp_path / "bare.bin"
        path.write_bytes(build_host_elf([(".text.k", b"\x00" * 64)], e_machine=205))
        blobs = list(ZeBinaryIngestPlugin().extract(path))
        assert len(blobs) == 1
        assert blobs[0].container_metadata["e_flags"] == 0
        assert blobs[0].target_arch == "unknown"

    def test_spv_is_not_advertised(self) -> None:
        """``detect`` hard-requires ELF magic, so a SPIR-V module could never
        reach this plugin however it was named."""
        plugin = ZeBinaryIngestPlugin()
        assert ".spv" not in plugin.supported_extensions
        spv = FIXTURES / "spirv" / "minimal_compute.spv"
        assert plugin.detect(spv, head_of(spv)) is False


# ---------------------------------------------------------------------------
# 5. amd_offload keeps xnack out of the processor name
# ---------------------------------------------------------------------------


class TestAmdTargetId:
    @pytest.mark.parametrize(
        "target_id, processor, features",
        [
            ("gfx90a:xnack+", "gfx90a", ["xnack+"]),
            ("gfx908:xnack-", "gfx908", ["xnack-"]),
            ("gfx90a", "gfx90a", []),
            ("gfx942:sramecc+:xnack-", "gfx942", ["sramecc+", "xnack-"]),
        ],
    )
    def test_features_do_not_leak_into_the_processor(self, target_id: str, processor: str, features: list[str]) -> None:
        assert _split_target_id(target_id) == (processor, features)

    def test_one_kernel_three_builds_one_processor(self) -> None:
        """``str.strip(":+")`` gave these three the same kernel under three
        different ``target_arch`` values."""
        names = {_split_target_id(t)[0] for t in ("gfx90a", "gfx90a:xnack+", "gfx90a:xnack-")}
        assert names == {"gfx90a"}


# ---------------------------------------------------------------------------
# 6. nvgi finds an NVGI header that is not at offset 0
# ---------------------------------------------------------------------------


def build_dumped_vbios(nvgi_offset: int = 0x10000, size: int = 0x40000) -> bytes:
    """A VBIOS as it comes off a card: option ROM first, NVGI behind it."""
    buf = bytearray(size)
    # Legacy PCI option ROM at offset 0.
    buf[0:2] = b"\x55\xaa"
    buf[2] = 8  # 8 * 512 bytes
    struct.pack_into("<H", buf, 0x18, 0x1C)
    buf[0x1C:0x20] = b"PCIR"
    struct.pack_into("<H", buf, 0x20, 0x10DE)  # vendor id
    struct.pack_into("<H", buf, 0x22, 0x20B2)  # device id
    # NVGI image behind it.
    buf[nvgi_offset : nvgi_offset + 4] = b"NVGI"
    struct.pack_into("<I", buf, nvgi_offset + 4, 0x1234)
    struct.pack_into("<I", buf, nvgi_offset + 0x0C, 0x000010DE)
    return bytes(buf)


class TestNvgiDetection:
    def test_detects_a_dumped_rom_whose_nvgi_is_not_first(self, tmp_path: Path) -> None:
        path = tmp_path / "a100.rom"
        path.write_bytes(build_dumped_vbios())
        head = head_of(path)
        assert head[:4] != b"NVGI", "the dump must actually start with the option ROM"
        assert NvgiVbiosIngestPlugin().detect(path, head) is True

    def test_still_detects_a_raw_nvgi_image(self, tmp_path: Path) -> None:
        path = tmp_path / "raw.rom"
        path.write_bytes(build_dumped_vbios(nvgi_offset=0))
        assert NvgiVbiosIngestPlugin().detect(path, head_of(path)) is True

    def test_does_not_claim_an_unrelated_file(self, tmp_path: Path) -> None:
        path = tmp_path / "junk.rom"
        path.write_bytes(b"\x55\xaa" + b"\x00" * 4096)
        assert NvgiVbiosIngestPlugin().detect(path, head_of(path)) is False

    def test_header_fields_are_read_relative_to_the_header(self, tmp_path: Path) -> None:
        path = tmp_path / "a100.rom"
        path.write_bytes(build_dumped_vbios(nvgi_offset=0x10000))
        image = next(iter(NvgiVbiosIngestPlugin().extract(path)))
        assert image.container_metadata["nvgi_header_offset"] == 0x10000
        assert image.container_metadata["image_table_offset"] == "0x00001234"
        assert image.container_metadata["vendor_word_at_0x0c"] == "0x000010de"

    def test_extraction_method_names_the_plugin(self, tmp_path: Path) -> None:
        path = tmp_path / "a100.rom"
        path.write_bytes(build_dumped_vbios())
        blobs = list(NvgiVbiosIngestPlugin().extract(path))
        assert blobs
        assert {b.extraction_method for b in blobs} == {"nvgi_vbios"}
        assert {b.container_metadata["extraction_variant"] for b in blobs} == {"vbios_image", "pci_oprom"}
        assert all(b.vendor == "nvidia" for b in blobs)

    # The magic is four ASCII letters. Any file whose first four characters
    # happen to be those was claimed and returned whole as a VBIOS, so the
    # header needs a second field to corroborate it. These are the cases that
    # a magic-only detector cannot decline.

    @pytest.mark.parametrize(
        ("what", "body"),
        [
            ("a sentence that starts with the word", b"NVGI is the Ampere+ VBIOS container format.\n" * 40),
            ("a log line", b"NVGI: parse failed at 0x1234\n" * 60),
            ("a header with no vendor id and a table pointing nowhere", b"NVGI" + b"\xff" * 4092),
            ("a header whose table offset is inside its own header", b"NVGI" + bytes([4]) + b"\x00" * 4091),
        ],
    )
    def test_four_letters_are_not_enough(self, tmp_path: Path, what: str, body: bytes) -> None:
        path = tmp_path / "maybe.rom"
        path.write_bytes(body)
        assert NvgiVbiosIngestPlugin().detect(path, head_of(path)) is False, what

    def test_nothing_reaches_the_public_api_from_a_file_that_merely_says_nvgi(self, tmp_path: Path) -> None:
        """The end-to-end statement: no ``nvgi`` blob out of a text file."""
        import gpu_extract

        path = tmp_path / "notes.rom"
        path.write_bytes(b"NVGI is the Ampere+ VBIOS container format.\n" * 40)
        assert [b for b in gpu_extract.extract_blobs(path) if b.container_format == "nvgi"] == []

    def test_a_real_header_is_still_claimed(self, tmp_path: Path) -> None:
        """The companion the four tests above need.

        Tightening detection until nothing is claimed would satisfy them all.
        This is the case that must keep working, asserted on the same builder.
        """
        path = tmp_path / "a100.rom"
        path.write_bytes(build_dumped_vbios(nvgi_offset=0))
        assert NvgiVbiosIngestPlugin().detect(path, head_of(path)) is True
        assert [b for b in NvgiVbiosIngestPlugin().extract(path) if b.container_format == "nvgi"]


# ---------------------------------------------------------------------------
# 7. gsp reports the silicon vendor
# ---------------------------------------------------------------------------


def build_gsp_wrapper(fwimage: bytes) -> bytes:
    """A LibOS wrapper ELF: relocatable RISC-V, one ``.fwimage`` section."""
    names = b"\x00.fwimage\x00.shstrtab\x00"
    body = fwimage + names
    shoff = 64 + len(body)
    header = bytearray(64)
    header[0:4] = b"\x7fELF"
    header[4] = 2
    header[5] = 1
    header[6] = 1
    struct.pack_into("<HHIQQQIHHHHHH", header, 16, 1, 0xF3, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 2)
    table = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    table += struct.pack("<IIQQQQIIQQ", 1, 1, 2, 0, 64, len(fwimage), 0, 0, 8, 0)
    table += struct.pack("<IIQQQQIIQQ", 10, 3, 0, 0, 64 + len(fwimage), len(names), 0, 0, 1, 0)
    return bytes(header) + body + table


class TestGspVendor:
    def test_vendor_is_the_silicon_vendor(self, tmp_path: Path) -> None:
        """The GSP is a RISC-V core on an NVIDIA die.  ``"nvidia_gsp"`` put the
        format in the vendor field; ``container_format`` already carries it."""
        path = tmp_path / "gsp_ga10x.bin"
        path.write_bytes(build_gsp_wrapper(b"\x00" * 4096))

        plugin = GspRiscvIngestPlugin()
        assert plugin.detect(path, head_of(path)) is True
        blobs = list(plugin.extract(path))
        assert blobs
        assert {b.vendor for b in blobs} == {"nvidia"}
        assert {b.extraction_method for b in blobs} == {"gsp_riscv"}
        assert blobs[0].container_format == "libos_wrapper_elf"
        assert blobs[0].container_metadata["extraction_variant"] == "wrapper"
