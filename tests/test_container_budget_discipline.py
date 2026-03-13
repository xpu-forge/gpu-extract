# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regression tests for the container bounds that were not being enforced.

Every test here pins a defect that was reproduced on a real input before it was
fixed, and each is written so that reverting the fix breaks it:

* ``fatbin`` had no output budget and validated a payload only when the payload
  was long enough to hold the ELF magic, so a 480 KiB file of 24-byte
  zero-payload entries yielded 20,000 blobs of nothing.
* ``ze_binary`` was not on the shared bounds layer at all; a host ELF whose
  offload sections all named the same zebin turned 1.3 MiB into 4.7 GB.
* ``cubin`` and ``fatbin`` read their input with no size cap and caught only
  ``OSError``, so a sparse file raised ``MemoryError`` -- not an
  ``ExtractError`` -- and ended the caller's whole directory sweep.
* :class:`~gpu_extract._safe.Budget`'s floor was 64 MiB, which no artifact in
  an earlier, larger fixture set approached, so the budget had never fired.
* The HSA-note target override was applied to standalone code objects and not
  to the ones embedded in a host ELF.
* :func:`gpu_extract._elf.read_sections_from_file` gave up on a truncated
  section table while its in-memory twin clamped, so ``detect()`` and
  ``extract()`` disagreed about the same file.
* A ``.hip_fatbin`` inside a host ELF was carved by two plugins at once, with
  disjoint metadata on the two copies.
"""

from __future__ import annotations

import hashlib
import struct
import time
from pathlib import Path
from typing import Any

import pytest

from gpu_extract import _elf, extract_blobs
from gpu_extract._safe import MAX_BLOBS_PER_CONTAINER, OUTPUT_SIZE_FLOOR, OUTPUT_SIZE_RATIO, Budget
from gpu_extract.exceptions import ExtractError
from gpu_extract.plugins.amd_offload import AmdOffloadIngestPlugin, describe_code_object
from gpu_extract.plugins.cubin import CubinIngestPlugin
from gpu_extract.plugins.fatbin import FatbinIngestPlugin
from gpu_extract.plugins.host_elf import HostElfIngestPlugin
from gpu_extract.plugins.ze_binary import ZeBinaryIngestPlugin

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SHA256_OF_NOTHING = hashlib.sha256(b"").hexdigest()

ELF_MAGIC = b"\x7fELF"
EM_X86_64 = 62
EM_INTELGT = 205
EM_CUDA = 190
EM_AMDGPU = 224


# ---------------------------------------------------------------------------
# Builders.  Deliberately local: the shared conftest builders describe
# well-formed containers, and everything below is malformed on purpose.
# ---------------------------------------------------------------------------


def elf64(e_machine: int, e_flags: int, sections: list[dict[str, Any]], *, shstrndx: int, body: bytes = b"") -> bytes:
    """A 64-bit little-endian ELF with a caller-supplied section header table."""
    shoff = 64 + len(body)
    hdr = bytearray(64)
    hdr[0:4] = ELF_MAGIC
    hdr[4], hdr[5], hdr[6] = 2, 1, 1
    struct.pack_into(
        "<HHIQQQIHHHHHH", hdr, 16, 1, e_machine, 1, 0, 0, shoff, e_flags, 64, 0, 0, 64, len(sections), shstrndx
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


def host_elf_with_section(name: str, payload: bytes, *, repeats: int = 1, e_machine: int = EM_X86_64) -> bytes:
    """A host ELF carrying *repeats* sections all named *name* over one payload."""
    names = b"\x00" + name.encode() + b"\x00.shstrtab\x00"
    body = payload + names
    sections: list[dict[str, Any]] = [{"type": 0}]
    sections += [{"name": 1, "type": 1, "offset": 64, "size": len(payload)} for _ in range(repeats)]
    sections.append({"name": 1 + len(name) + 1, "type": 3, "offset": 64 + len(payload), "size": len(names)})
    return elf64(e_machine, 0, sections, shstrndx=len(sections) - 1, body=body)


def fatbin(entries: bytes, header_size: int = 16) -> bytes:
    return struct.pack("<IHHQ", 0xBA55ED50, 1, header_size, len(entries)) + entries


def fatbin_entry(payload: bytes, *, kind: int = 2, sm: int = 80, declared_size: int | None = None) -> bytes:
    """One 24-byte fatbin entry header plus its payload."""
    size = len(payload) if declared_size is None else declared_size
    return struct.pack("<HHIQII", kind, 0, 24, size, 0, sm) + payload


def minimal_elf_payload(e_machine: int, e_flags: int = 0) -> bytes:
    """The smallest thing that reads as an ELF of *e_machine*."""
    return elf64(e_machine, e_flags, [{"type": 0}], shstrndx=0)


def clang_offload_bundle(entries: list[tuple[str, bytes]]) -> bytes:
    """A ``__CLANG_OFFLOAD_BUNDLE__`` -- what a real ``.hip_fatbin`` holds."""
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    header = magic + struct.pack("<Q", len(entries))
    for _triple, payload in entries:
        header += struct.pack("<QQQ", 0, len(payload), 0)  # placeholder, rewritten below
    # Two passes: the header size is only known once every triple is measured.
    head_len = len(magic) + 8 + sum(24 + len(t.encode()) for t, _ in entries)
    head = bytearray(magic + struct.pack("<Q", len(entries)))
    body = bytearray()
    for triple, payload in entries:
        head += struct.pack("<QQQ", head_len + len(body), len(payload), len(triple.encode()))
        head += triple.encode()
        body += payload
    assert len(head) == head_len
    return bytes(head) + bytes(body)


# ---------------------------------------------------------------------------
# 1. fatbin: no blob cap, and empty payloads waved through
# ---------------------------------------------------------------------------


class TestFatbinPayloadsAndCaps:
    def test_zero_payload_entries_yield_no_blobs(self, tmp_path: Path) -> None:
        """480 KiB of 24-byte zero-payload entries produced 20,000 blobs, every
        one of them zero bytes with the sha256 of the empty string."""
        path = tmp_path / "bomb.fatbin"
        path.write_bytes(fatbin(fatbin_entry(b"") * 20000))

        blobs = list(FatbinIngestPlugin().extract(path))

        assert blobs == []
        assert SHA256_OF_NOTHING not in {b.blob_id for b in blobs}

    @pytest.mark.parametrize("payload_len", [0, 1, 3, 4, 51])
    def test_a_payload_too_short_to_be_an_elf_is_refused(self, payload_len: int, tmp_path: Path) -> None:
        """The check was ``len(payload) >= 4 and payload[:4] != ELF_MAGIC``.
        Its left half switched validation *off* for the short payloads."""
        payload = (ELF_MAGIC + b"\x00" * 64)[:payload_len]
        path = tmp_path / "short.fatbin"
        path.write_bytes(fatbin(fatbin_entry(payload)))

        assert list(FatbinIngestPlugin().extract(path)) == []

    def test_the_elf_magic_check_does_not_depend_on_the_size_gate(self, tmp_path: Path, monkeypatch) -> None:
        """Two independent gates, deliberately.

        The size gate above rejects anything too short to be an ELF, which
        makes the magic check unreachable for short payloads -- so a reviewer
        could relax either one and the suite would stay green on the strength
        of the other.  With the size gate neutered, the magic check alone must
        still refuse a payload of nothing: that is the half that was written as
        ``len(payload) >= 4 and payload[:4] != ELF_MAGIC``, whose left operand
        switched the check off for exactly the payloads that needed it.
        """
        monkeypatch.setattr("gpu_extract.plugins.fatbin.MIN_ELF_PAYLOAD_BYTES", 0)
        path = tmp_path / "empty_payloads.fatbin"
        path.write_bytes(fatbin(fatbin_entry(b"") * 64))

        blobs = list(FatbinIngestPlugin().extract(path))
        assert blobs == []

    def test_a_real_multi_entry_fatbin_is_unaffected(self) -> None:
        path = FIXTURES / "cubins" / "saxpy.fatbin"
        blobs = list(FatbinIngestPlugin().extract(path))
        assert blobs, "the committed fatbin fixture must still extract"
        assert all(b.raw_bytes[:4] == ELF_MAGIC for b in blobs)
        assert all(len(b.raw_bytes) > 52 for b in blobs)

    def test_one_blob_per_seventy_six_bytes_hits_the_blob_cap(self, tmp_path: Path) -> None:
        """A fatbin may describe an entry per few dozen bytes; nothing counted
        them, so the only limit was the size of the file."""
        entry = fatbin_entry(minimal_elf_payload(EM_CUDA)[:64])
        path = tmp_path / "many.fatbin"
        path.write_bytes(fatbin(entry * (MAX_BLOBS_PER_CONTAINER + 16)))

        with pytest.raises(ExtractError, match=r"more than \d+ blobs"):
            list(FatbinIngestPlugin().extract(path))

    def test_walking_more_entries_than_any_real_container_holds_is_refused(self, tmp_path: Path) -> None:
        """Entries that are skipped rather than emitted are still entries."""
        ptx_entry = fatbin_entry(b"", kind=1)  # PTX: parsed, then skipped
        path = tmp_path / "walk.fatbin"
        path.write_bytes(fatbin(ptx_entry * 70000))

        with pytest.raises(ExtractError, match=r"more than \d+ entries"):
            list(FatbinIngestPlugin().extract(path))


# ---------------------------------------------------------------------------
# 2. ze_binary: 3,530x amplification, and not on the bounds layer at all
# ---------------------------------------------------------------------------


class TestZeBinaryAmplification:
    def test_sections_that_all_name_one_payload_are_refused(self, tmp_path: Path) -> None:
        """4,500 ``.intel.gpu`` sections over one 1 MiB zebin turned a 1.3 MiB
        input into 4.7 GB of identical blobs in three seconds."""
        payload = minimal_elf_payload(EM_INTELGT).ljust(64 * 1024, b"\x00")
        path = tmp_path / "amp.so"
        path.write_bytes(host_elf_with_section(".intel.gpu", payload, repeats=512))

        start = time.monotonic()
        with pytest.raises(ExtractError, match="overlaps"):
            list(ZeBinaryIngestPlugin().extract(path))
        assert time.monotonic() - start < 10.0

    def test_one_offload_section_still_extracts(self, tmp_path: Path) -> None:
        payload = minimal_elf_payload(EM_INTELGT).ljust(4096, b"\x00")
        path = tmp_path / "one.so"
        path.write_bytes(host_elf_with_section(".intel.gpu", payload))

        blobs = list(ZeBinaryIngestPlugin().extract(path))
        assert len(blobs) == 1
        assert blobs[0].vendor == "intel"

    @pytest.mark.parametrize("name", ["saxpy_tgllp.bin", "relu_forward_dg2.bin", "gemm_naive_mtl.bin"])
    def test_real_zebins_are_unaffected(self, name: str) -> None:
        blobs = list(ZeBinaryIngestPlugin().extract(FIXTURES / "ze_binaries" / name))
        assert len(blobs) == 1
        assert blobs[0].target_arch != "unknown"


# ---------------------------------------------------------------------------
# 3. MemoryError must not escape, and must not end the sweep
# ---------------------------------------------------------------------------


def _sparse(path: Path, header: bytes, size: int) -> Path:
    with path.open("wb") as fh:
        fh.write(header)
        fh.truncate(size)
    return path


class TestOversizedInputsAreRefusedNotFatal:
    @pytest.mark.parametrize(
        "plugin, header",
        [
            (CubinIngestPlugin(), elf64(EM_CUDA, 0x50, [{"type": 0}], shstrndx=0)),
            (FatbinIngestPlugin(), fatbin(b"")),
            (ZeBinaryIngestPlugin(), elf64(EM_INTELGT, 0, [{"type": 0}], shstrndx=0)),
        ],
    )
    def test_a_three_gigabyte_sparse_input_raises_extract_error(self, plugin, header, tmp_path: Path) -> None:
        path = _sparse(tmp_path / "huge.bin", header, 3 * 1024 * 1024 * 1024)
        with pytest.raises(ExtractError):
            list(plugin.extract(path))

    @pytest.mark.parametrize("plugin_cls", [CubinIngestPlugin, FatbinIngestPlugin, ZeBinaryIngestPlugin])
    def test_memory_error_while_reading_becomes_extract_error(self, plugin_cls, tmp_path: Path, monkeypatch) -> None:
        """``read_bytes`` raising MemoryError is not hypothetical: a sparse file
        is a few kilobytes on disk and gigabytes once read."""
        path = tmp_path / "input.bin"
        path.write_bytes(elf64(EM_CUDA, 0x50, [{"type": 0}], shstrndx=0) + fatbin(b""))

        def boom(self: Path) -> bytes:
            raise MemoryError

        monkeypatch.setattr(Path, "read_bytes", boom)
        with pytest.raises(ExtractError):
            list(plugin_cls().extract(path))

    def test_one_unreadable_cubin_does_not_end_the_sweep(self, tmp_path: Path) -> None:
        """The README promises a single malformed container does not stop the
        rest.  MemoryError is not an ExtractError, so it did."""
        _sparse(tmp_path / "a_huge.cubin", elf64(EM_CUDA, 0x50, [{"type": 0}], shstrndx=0), 3 * 1024 * 1024 * 1024)
        good = tmp_path / "b_small.cubin"
        good.write_bytes(elf64(EM_CUDA, 0x50, [{"type": 0}], shstrndx=0))

        seen = [blob.source_artifact.name for path in sorted(tmp_path.iterdir()) for blob in extract_blobs(path)]

        assert seen == ["b_small.cubin"]


# ---------------------------------------------------------------------------
# 4. The budget must be able to fire on something a test can construct
# ---------------------------------------------------------------------------


class TestBudgetCanActuallyFire:
    def test_the_floor_does_not_sit_above_every_reachable_input(self) -> None:
        """``max(64 MiB, input * 8)`` could not bind below an 8 MiB input, and
        the largest artifact in an earlier, larger fixture set was 630,632 bytes."""
        largest_corpus_output = 630_632
        assert OUTPUT_SIZE_FLOOR > largest_corpus_output, "the floor must clear every real artifact"
        assert OUTPUT_SIZE_FLOOR // OUTPUT_SIZE_RATIO < 200 * 1024, "the ratio must bind on a constructible input"

    def test_a_hundred_kilobyte_container_is_held_to_a_reachable_ceiling(self) -> None:
        """With the 64 MiB floor a 96 KiB container could emit 680 times its own
        size before anything objected, which is why nothing ever did."""
        budget = Budget(96 * 1024, what="host ELF")
        assert budget.max_bytes == OUTPUT_SIZE_FLOOR
        budget.take(budget.max_bytes)
        with pytest.raises(ExtractError, match="ceiling"):
            budget.take(1)

    def test_the_ratio_governs_anything_bigger(self) -> None:
        budget = Budget(4 * 1024 * 1024)
        assert budget.max_bytes == 4 * 1024 * 1024 * OUTPUT_SIZE_RATIO

    def test_the_shipped_defaults_refuse_a_real_container(self, tmp_path: Path) -> None:
        """Not a unit test of Budget: a plugin, its own default budget, and an
        input a test can write down.

        The byte ceiling is not the bound that bites in these five plugins --
        every payload they emit is a distinct region of their input, so their
        output cannot exceed their input and the ratio can never bind.  What a
        crafted container *can* do is describe one payload per few dozen bytes,
        so the blob cap is the live half of the same budget.
        """
        entry = fatbin_entry(minimal_elf_payload(EM_CUDA)[:64])
        path = tmp_path / "many.fatbin"
        path.write_bytes(fatbin(entry * (MAX_BLOBS_PER_CONTAINER + 1)))
        assert path.stat().st_size < 512 * 1024, "the input has to be small to make the point"

        with pytest.raises(ExtractError, match="blobs"):
            list(FatbinIngestPlugin().extract(path))


# ---------------------------------------------------------------------------
# 5. The HSA-note override applies wherever the code object came from
# ---------------------------------------------------------------------------


class TestHsaOverrideOnEveryPath:
    """``e_flags`` is the source this module is documented as not trusting."""

    LYING_MACH = 0x41  # gfx1100, on an object whose HSA note says gfx940

    @pytest.fixture()
    def lying_code_object(self) -> bytes:
        source = FIXTURES / "code_objects" / "saxpy_gfx940.co"
        if not source.exists():
            pytest.skip(f"missing committed fixture: {source}")
        raw = bytearray(source.read_bytes())
        raw[48] = self.LYING_MACH  # e_flags low byte
        patched = bytes(raw)
        gfx, metadata = describe_code_object(patched)
        assert metadata.get("hsa"), "the fixture must carry an HSA metadata note"
        return patched

    def test_standalone_and_embedded_agree_on_one_object(self, lying_code_object: bytes, tmp_path: Path) -> None:
        plugin = AmdOffloadIngestPlugin()

        solo = tmp_path / "lying.co"
        solo.write_bytes(lying_code_object)
        standalone = [b.target_arch for b in plugin.extract(solo)]

        host = tmp_path / "lying_host.so"
        host.write_bytes(host_elf_with_section(".hip_fatbin", lying_code_object))
        embedded = [b.target_arch for b in plugin.extract(host)]

        assert standalone == ["gfx940"]
        assert embedded == standalone, "e_flags said gfx1100 on both; only one path asked the HSA note"

    def test_the_embedded_blob_records_the_target_id_it_resolved(
        self, lying_code_object: bytes, tmp_path: Path
    ) -> None:
        host = tmp_path / "lying_host.so"
        host.write_bytes(host_elf_with_section(".hip_fatbin", lying_code_object))
        blobs = list(AmdOffloadIngestPlugin().extract(host))
        assert [b.container_metadata.get("target_id") for b in blobs] == ["gfx940"]


# ---------------------------------------------------------------------------
# 6. detect() and extract() read one section table, not two
# ---------------------------------------------------------------------------


class TestElfTruncationIsClampedBothWays:
    @staticmethod
    def _elf_claiming_more_sections(extra: int) -> bytes:
        raw = bytearray(host_elf_with_section(".hip_fatbin", b"\x00" * 256))
        declared = struct.unpack_from("<H", raw, 60)[0]
        struct.pack_into("<H", raw, 60, declared + extra)  # e_shnum
        return bytes(raw)

    @pytest.mark.parametrize("extra", [1, 2, 8, 4096])
    def test_the_seek_reader_and_the_in_memory_reader_agree(self, extra: int, tmp_path: Path) -> None:
        """The seek reader bailed out entirely; the in-memory one returned every
        entry that was present.  Two halves of one plugin, two answers."""
        raw = self._elf_claiming_more_sections(extra)
        path = tmp_path / "trunc.so"
        path.write_bytes(raw)

        with path.open("rb") as fh:
            _hdr, from_file = _elf.read_sections_from_file(fh, len(raw))
        hdr = _elf.parse_elf_header(raw)
        in_memory = _elf.parse_section_headers(raw, hdr)
        _elf.resolve_section_names(raw, in_memory, hdr["e_shstrndx"])

        assert [s["name"] for s in from_file] == [s["name"] for s in in_memory]
        assert ".hip_fatbin" in [s["name"] for s in from_file]

    @pytest.mark.parametrize("extra", [1, 4096])
    def test_detect_agrees_with_what_extract_can_see(self, extra: int, tmp_path: Path) -> None:
        raw = self._elf_claiming_more_sections(extra)
        path = tmp_path / "trunc.so"
        path.write_bytes(raw)

        assert HostElfIngestPlugin().detect(path, raw[:1024]) is True
        assert AmdOffloadIngestPlugin().detect(path, raw[:1024]) is True

    def test_a_section_table_starting_past_the_end_still_yields_nothing(self, tmp_path: Path) -> None:
        raw = bytearray(host_elf_with_section(".hip_fatbin", b"\x00" * 64))
        struct.pack_into("<Q", raw, 40, len(raw) + 4096)  # e_shoff past EOF
        path = tmp_path / "beyond.so"
        path.write_bytes(bytes(raw))

        with path.open("rb") as fh:
            _hdr, sections = _elf.read_sections_from_file(fh, len(raw))
        assert sections == []
        assert HostElfIngestPlugin().detect(path, bytes(raw)[:1024]) is False


# ---------------------------------------------------------------------------
# 7. One plugin owns an embedded .hip_fatbin
# ---------------------------------------------------------------------------


class TestHipFatbinHasOneOwner:
    @staticmethod
    def _hip_host_binary() -> bytes:
        co = (FIXTURES / "code_objects" / "saxpy_gfx940.co").read_bytes()
        bundle = clang_offload_bundle(
            [
                ("host-x86_64-unknown-linux--", b""),
                ("hipv4-amdgcn-amd-amdhsa--gfx940", co),
            ]
        )
        return host_elf_with_section(".hip_fatbin", bundle)

    def test_amd_offload_stands_down_for_a_bundle_carrying_section(self, tmp_path: Path) -> None:
        """Both plugins carved the same section, so every AMD blob in a real
        ROCm host binary came back twice."""
        path = tmp_path / "hip_app"
        path.write_bytes(self._hip_host_binary())

        assert list(AmdOffloadIngestPlugin().extract(path)) == []
        assert len(list(HostElfIngestPlugin().extract(path))) == 1

    def test_amd_offload_still_owns_a_section_that_is_not_a_bundle(self, tmp_path: Path) -> None:
        """Standing down is scoped to the format host_elf can read; raw code
        objects concatenated into a section are still this plugin's job."""
        co = (FIXTURES / "code_objects" / "saxpy_gfx940.co").read_bytes()
        path = tmp_path / "raw_hip"
        path.write_bytes(host_elf_with_section(".hip_fatbin", co))

        assert [b.target_arch for b in AmdOffloadIngestPlugin().extract(path)] == ["gfx940"]

    def test_the_surviving_blob_carries_both_plugins_metadata(self, tmp_path: Path) -> None:
        """The two copies had disjoint metadata, six keys against five, so a
        dedup by ``blob_id`` silently discarded the richer one."""
        path = tmp_path / "hip_app"
        path.write_bytes(self._hip_host_binary())

        blobs = list(HostElfIngestPlugin().extract(path))
        assert len(blobs) == 1
        keys = set(blobs[0].container_metadata)

        # What the bundle reader knew.
        assert {"clang_bundle_triple", "clang_bundle_entry_index", "clang_bundle_offset", "clang_bundle_size"} <= keys
        # What only the code-object reader knew.
        assert {"e_flags", "hsa", "kernel_names", "sections", "host_section", "embedded_offset"} <= keys
        assert blobs[0].extraction_method == "host_elf"
        assert blobs[0].container_metadata["extraction_variant"] == "amd_clang_bundle"

    def test_no_code_object_is_emitted_twice_from_one_file(self, tmp_path: Path) -> None:
        path = tmp_path / "hip_app"
        path.write_bytes(self._hip_host_binary())

        ids = [blob.blob_id for blob in extract_blobs(path)]
        assert len(ids) == len(set(ids)), "one file, one blob per distinct code object"

    def test_the_real_rocm_binary_yields_each_object_once(self) -> None:
        real = FIXTURES / "host_elf" / "hip_fat_binary"
        if not real.exists():
            pytest.skip(f"missing committed fixture: {real}")

        blobs = list(extract_blobs(real))
        assert len(blobs) == len({b.blob_id for b in blobs}) == 2
        assert sorted(b.target_arch for b in blobs) == ["gfx1100", "gfx900"]
        for blob in blobs:
            assert {"hsa", "clang_bundle_triple"} <= set(blob.container_metadata)


# ---------------------------------------------------------------------------
# 8. A section header's (offset, size) is two numbers the input chose
# ---------------------------------------------------------------------------


SHT_NOBITS = 8


@pytest.fixture()
def captured_warnings():
    """Collect loguru WARNING records; loguru does not feed pytest's caplog."""
    from loguru import logger

    records: list[str] = []
    sink_id = logger.add(records.append, level="WARNING", format="{message}")
    try:
        yield records
    finally:
        logger.remove(sink_id)


class TestHostElfSectionExtents:
    """``raw[max(0, off) : max(0, off) + max(0, size)]`` clamps, and a clamp is
    a fabrication: it returns bytes belonging to a different section under the
    name of the one that asked.  The same defect was fixed in ``macho_host``
    and ``pe_host``; these pin the third sibling to the same three rules.
    """

    FATBIN = None  # filled in by _payload()

    @staticmethod
    def _payload() -> bytes:
        return (FIXTURES / "cubins" / "saxpy.fatbin").read_bytes()

    @classmethod
    def _image(cls, gpu_records: list[dict[str, Any]], *, decoy_in_rodata: bool = True) -> bytes:
        """A host ELF whose ``.nv_fatbin`` records are supplied by the caller.

        ``.rodata`` holds a fatbin the GPU sections do *not* cover.  Only a
        record reaching outside its own declared-and-valid extent can find it,
        so a blob carved from it is proof of the fabrication rather than a
        proxy for it.
        """
        names = b"\x00.nv_fatbin\x00.shstrtab\x00.rodata\x00"
        filler = b"\x00" * len(cls._payload())
        rodata = cls._payload() if decoy_in_rodata else filler
        body = filler + names + rodata
        str_off = 64 + len(filler)
        rodata_off = str_off + len(names)
        sections: list[dict[str, Any]] = [{"type": 0}]
        sections += gpu_records
        sections.append({"name": 12, "type": 3, "offset": str_off, "size": len(names)})
        sections.append({"name": 22, "type": 1, "offset": rodata_off, "size": len(rodata)})
        return elf64(EM_X86_64, 0, sections, shstrndx=len(gpu_records) + 1, body=body)

    @classmethod
    def _honest_record(cls) -> dict[str, Any]:
        return {"name": 1, "type": 1, "offset": 64, "size": len(cls._payload())}

    def test_the_control_finds_nothing_in_its_own_extent(self, tmp_path: Path) -> None:
        """The honest section holds no fatbin, so anything extracted from this
        image came from outside it.  Without this the tests below could pass
        for the wrong reason."""
        path = tmp_path / "control.so"
        path.write_bytes(self._image([self._honest_record()]))
        assert list(HostElfIngestPlugin().extract(path)) == []

    def test_an_honest_record_over_real_content_still_extracts(self, tmp_path: Path) -> None:
        """And the rules must not reject a section that is simply correct."""
        payload = self._payload()
        names = b"\x00.nv_fatbin\x00.shstrtab\x00"
        body = payload + names
        raw = elf64(
            EM_X86_64,
            0,
            [
                {"type": 0},
                {"name": 1, "type": 1, "offset": 64, "size": len(payload)},
                {"name": 12, "type": 3, "offset": 64 + len(payload), "size": len(names)},
            ],
            shstrndx=2,
            body=body,
        )
        path = tmp_path / "honest.so"
        path.write_bytes(raw)
        assert len(list(HostElfIngestPlugin().extract(path))) == 1

    @pytest.mark.parametrize(
        "case, record",
        [
            ("starts inside the ELF header", {"name": 1, "type": 1, "offset": 0, "size": 1 << 13}),
            ("swallows its neighbours", {"name": 1, "type": 1, "offset": 64, "size": 1 << 13}),
        ],
    )
    def test_an_extent_the_file_cannot_hold_is_refused(
        self, case: str, record: dict[str, Any], tmp_path: Path, captured_warnings
    ) -> None:
        """Each of these reached ``.rodata`` and emitted its fatbin under the
        name ``.nv_fatbin``, with nothing logged at any level."""
        path = tmp_path / "hostile.so"
        path.write_bytes(self._image([record]))

        assert list(HostElfIngestPlugin().extract(path)) == [], case
        assert HostElfIngestPlugin().detect(path, path.read_bytes()[:1024]) is False, case
        assert any("skipped" in message and ".nv_fatbin" in message for message in captured_warnings), case

    @staticmethod
    def _table_first_image(gpu_size: int) -> bytes:
        """An ELF whose section table sits directly after the header.

        A legal layout, and the one that isolates the end-of-file rule: with
        the table at the end -- where a linker normally puts it -- any extent
        running past EOF necessarily crosses the table too, so the structural
        rule would catch it and the end-of-file rule could be deleted without
        any test noticing.
        """
        payload = (FIXTURES / "cubins" / "saxpy.fatbin").read_bytes()
        names = b"\x00.nv_fatbin\x00.shstrtab\x00"
        table_bytes = 64 * 3
        content_start = 64 + table_bytes
        sections: list[dict[str, Any]] = [
            {"type": 0},
            {"name": 1, "type": 1, "offset": content_start, "size": gpu_size},
            {"name": 12, "type": 3, "offset": content_start + len(payload), "size": len(names)},
        ]
        hdr = bytearray(64)
        hdr[0:4] = ELF_MAGIC
        hdr[4], hdr[5], hdr[6] = 2, 1, 1
        struct.pack_into("<HHIQQQIHHHHHH", hdr, 16, 1, EM_X86_64, 1, 0, 0, 64, 0, 64, 0, 0, 64, 3, 2)
        table = b"".join(
            struct.pack(
                "<IIQQQQIIQQ",
                sec.get("name", 0),
                sec.get("type", 1),
                0,
                0,
                sec.get("offset", 0),
                sec.get("size", 0),
                0,
                0,
                1,
                0,
            )
            for sec in sections
        )
        return bytes(hdr) + table + payload + names

    def test_an_extent_ending_past_the_file_is_refused_not_truncated(self, tmp_path: Path, captured_warnings) -> None:
        """A slice clamps to EOF and hands back a short prefix under the
        section's name.  The honest control below shows the layout itself is
        fine, so it is the length that is being rejected."""
        honest = tmp_path / "table_first_honest.so"
        honest.write_bytes(self._table_first_image((FIXTURES / "cubins" / "saxpy.fatbin").stat().st_size))
        assert len(list(HostElfIngestPlugin().extract(honest))) == 1

        path = tmp_path / "table_first_overrun.so"
        path.write_bytes(self._table_first_image(4 << 30))
        assert list(HostElfIngestPlugin().extract(path)) == []
        assert any("does not fit" in message for message in captured_warnings)

    @pytest.mark.parametrize("size, expected_blobs", [(64, 1), (256, 0)])
    def test_a_record_running_into_the_section_header_table_is_refused(
        self, size: int, expected_blobs: int, tmp_path: Path
    ) -> None:
        """ELF differs from its two siblings: the linker puts the section table
        at the *end*, so the structural region is not a single prefix and a
        "starts after the headers" rule alone would miss this.

        The section sits in padding that no other section claims and ends
        inside the file, so neither the overlap rule nor the end-of-file rule
        can account for the refusal -- only the structural one.  The 64-byte
        case stops just short of the table and must survive.
        """
        payload = self._payload()
        names = b"\x00.nv_fatbin\x00.shstrtab\x00"
        padding = b"\x00" * 128
        body = payload + names + padding
        table_start = 64 + len(body)
        raw = elf64(
            EM_X86_64,
            0,
            [
                {"type": 0},
                {"name": 1, "type": 1, "offset": table_start - 128, "size": size},
                {"name": 12, "type": 3, "offset": 64 + len(payload), "size": len(names)},
            ],
            shstrndx=2,
            body=body,
        )
        path = tmp_path / f"table_{size}.so"
        path.write_bytes(raw)
        # The padding holds no fatbin, so a surviving section yields no blob;
        # count sections rather than blobs to observe the rule directly.
        usable = HostElfIngestPlugin()._gpu_sections(path)
        assert len(usable) == expected_blobs

    def test_records_that_claim_the_same_bytes_are_all_refused(self, tmp_path: Path, captured_warnings) -> None:
        """200 records over one payload emitted 200 identical blobs -- a 30x
        amplification out of an 18 KiB file -- and named no culprit."""
        payload = self._payload()
        names = b"\x00.nv_fatbin\x00.shstrtab\x00"
        body = payload + names
        record = {"name": 1, "type": 1, "offset": 64, "size": len(payload)}
        raw = elf64(
            EM_X86_64,
            0,
            [{"type": 0}]
            + [dict(record) for _ in range(200)]
            + [{"name": 12, "type": 3, "offset": 64 + len(payload), "size": len(names)}],
            shstrndx=201,
            body=body,
        )
        path = tmp_path / "overlap.so"
        path.write_bytes(raw)

        assert list(HostElfIngestPlugin().extract(path)) == []
        assert any("also claims" in message for message in captured_warnings)

    def test_two_distinct_sections_are_not_mistaken_for_a_conflict(self, tmp_path: Path) -> None:
        """The overlap rule must reject overlap, not multiplicity."""
        payload = self._payload()
        names = b"\x00.nv_fatbin\x00.shstrtab\x00"
        body = payload + payload + names
        raw = elf64(
            EM_X86_64,
            0,
            [
                {"type": 0},
                {"name": 1, "type": 1, "offset": 64, "size": len(payload)},
                {"name": 1, "type": 1, "offset": 64 + len(payload), "size": len(payload)},
                {"name": 12, "type": 3, "offset": 64 + 2 * len(payload), "size": len(names)},
            ],
            shstrndx=3,
            body=body,
        )
        path = tmp_path / "two.so"
        path.write_bytes(raw)
        assert len(list(HostElfIngestPlugin().extract(path))) == 2

    def test_a_nobits_neighbour_does_not_conflict_a_real_section(self, tmp_path: Path) -> None:
        """SHT_NOBITS declares a size but occupies no file bytes, so its
        ``sh_offset`` is a placeholder that routinely collides with the section
        after it.  Real object files can declare a NOBITS extent running
        past their own end; entering those in the ledger would refuse the
        genuine section beside them."""
        payload = self._payload()
        names = b"\x00.nv_fatbin\x00.shstrtab\x00"
        body = payload + names
        raw = elf64(
            EM_X86_64,
            0,
            [
                {"type": 0},
                {"name": 1, "type": 1, "offset": 64, "size": len(payload)},
                # Fits inside the file, and lands exactly on the real section:
                # a NOBITS extent that overruns the file would be dropped by
                # the end-of-file rule instead, and the carve-out would go
                # untested.
                {"name": 12, "type": SHT_NOBITS, "offset": 64, "size": len(payload)},
                {"name": 12, "type": 3, "offset": 64 + len(payload), "size": len(names)},
            ],
            shstrndx=3,
            body=body,
        )
        path = tmp_path / "nobits.so"
        path.write_bytes(raw)
        assert len(list(HostElfIngestPlugin().extract(path))) == 1

    def test_a_file_that_shrinks_after_validation_is_caught_at_slice_time(
        self, tmp_path: Path, monkeypatch, captured_warnings
    ) -> None:
        """The length the extent was validated against came from ``stat()``.
        ``read_slice`` re-checks against the bytes actually in hand."""
        payload = self._payload()
        names = b"\x00.nv_fatbin\x00.shstrtab\x00"
        body = payload + names
        raw = elf64(
            EM_X86_64,
            0,
            [
                {"type": 0},
                {"name": 1, "type": 1, "offset": 64, "size": len(payload)},
                {"name": 12, "type": 3, "offset": 64 + len(payload), "size": len(names)},
            ],
            shstrndx=2,
            body=body,
        )
        path = tmp_path / "shrinks.so"
        path.write_bytes(raw)

        original = Path.read_bytes

        def truncated(self: Path) -> bytes:
            return original(self)[:128]

        monkeypatch.setattr(Path, "read_bytes", truncated)
        assert list(HostElfIngestPlugin().extract(path)) == []
        assert any("runs past the end" in message for message in captured_warnings)

    def test_the_real_rocm_host_binary_is_unaffected(self) -> None:
        real = FIXTURES / "host_elf" / "hip_fat_binary"
        if not real.exists():
            pytest.skip(f"missing committed fixture: {real}")
        assert len(list(HostElfIngestPlugin().extract(real))) == 2
