# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Two Intel defects that survived because the evidence was circular.

The architecture came from a table mapping the low byte of ``e_flags`` to a
product family. Real IGC output leaves ``e_flags`` at zero whatever the target,
so the table answered "Gen9" for Tiger Lake, DG2 and Meteor Lake alike -- and
because it was consulted first, the two sources that do know never ran. It
passed its tests because the only fixture it resolved was one synthesised from
the same assumption.

The host-ELF detector looked for the offload magic inside the first kilobyte.
An ELF puts section contents wherever the linker chose, so that found the magic
only in files small enough not to need finding.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from gpu_extract.plugins.ze_binary import (
    _ARCH_FROM_GFXCORE,
    _ARCH_FROM_INTELGT_PRODUCT_FAMILY,
    NT_INTELGT_GFXCORE_FAMILY,
    NT_INTELGT_PRODUCT_CONFIG,
    NT_INTELGT_PRODUCT_FAMILY,
    NT_INTELGT_ZEBIN_VERSION,
    ZeBinaryIngestPlugin,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ze_binaries"

#: Real IGC output, with the target that ``.note.intelgt.compat`` records.
REAL_ZEBINS = {
    "saxpy_tgllp.bin": "Gen12",
    "relu_forward_dg2.bin": "XeHPG",
    "gemm_naive_mtl.bin": "XeLPG",
}


@pytest.mark.parametrize(("name", "expected"), sorted(REAL_ZEBINS.items()))
def test_real_zebins_resolve_from_the_note(name: str, expected: str) -> None:
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"missing fixture {name}")

    raw = path.read_bytes()
    assert struct.unpack_from("<I", raw, 48)[0] == 0, "a real zebin leaves e_flags at zero"

    blobs = list(ZeBinaryIngestPlugin().extract(path))
    assert blobs, f"{name} yielded nothing"
    assert blobs[0].target_arch == expected


def test_no_e_flags_value_names_an_architecture(tmp_path: Path) -> None:
    """The deleted table must not come back by any route."""

    from tests.test_ingest_intel import _make_ze_binary

    seen = set()
    for flags in (0x00, 0x0C, 0x18, 0x20, 0x28, 0xFF):
        f = tmp_path / f"f{flags:02x}.bin"
        f.write_bytes(_make_ze_binary(product_family=flags, kernel_names=["k"]))
        blobs = list(ZeBinaryIngestPlugin().extract(f))
        seen.update(b.target_arch for b in blobs)
    assert seen == {"unknown"}, f"e_flags still names architectures: {sorted(seen)}"


def _host_elf_with_offload_section(section: str, pad: int) -> bytes:
    """An x86-64 host ELF whose section contents sit *pad* bytes in."""

    payload = b"__CLANG_OFFLOAD_BUNDLE__" + b"\x00" * 200
    names = b"\x00" + section.encode() + b"\x00" + b".shstrtab\x00"
    body = b"\x00" * pad + payload
    shoff = 64 + len(body) + len(names)

    eh = bytearray(64)
    eh[0:4] = b"\x7fELF"
    eh[4], eh[5], eh[6] = 2, 1, 1
    struct.pack_into("<H", eh, 16, 2)
    struct.pack_into("<H", eh, 18, 62)  # EM_X86_64
    struct.pack_into("<Q", eh, 40, shoff)
    struct.pack_into("<H", eh, 58, 64)
    struct.pack_into("<H", eh, 60, 3)
    struct.pack_into("<H", eh, 62, 2)

    s1 = bytearray(64)
    struct.pack_into("<I", s1, 0, 1)
    struct.pack_into("<I", s1, 4, 1)
    struct.pack_into("<Q", s1, 24, 64 + pad)
    struct.pack_into("<Q", s1, 32, len(payload))

    s2 = bytearray(64)
    struct.pack_into("<I", s2, 0, 1 + len(section) + 1)
    struct.pack_into("<I", s2, 4, 3)
    struct.pack_into("<Q", s2, 24, 64 + len(body))
    struct.pack_into("<Q", s2, 32, len(names))

    return bytes(eh) + body + names + b"\x00" * 64 + bytes(s1) + bytes(s2)


@pytest.mark.parametrize("pad", [100, 60_000])
def test_host_elf_detected_wherever_the_section_lives(tmp_path: Path, pad: int) -> None:
    """A section past the head must still be found. 60,000 is the realistic case."""

    f = tmp_path / f"app_{pad}.out"
    f.write_bytes(_host_elf_with_offload_section(".intel.gpu", pad))
    head = f.open("rb").read(1024)
    assert ZeBinaryIngestPlugin().detect(f, head), f"section at offset {64 + pad} was missed"


# ---------------------------------------------------------------------------
# The two value tables the note is decoded through
# ---------------------------------------------------------------------------
#
# The *mechanism* above is well tested: three real zebins, three different
# architectures, all resolved from `.note.intelgt.compat`. The tables that
# mechanism looks the answer up in were not. `_ARCH_FROM_GFXCORE` has eleven
# entries and exactly one was asserted -- via `saxpy_tgllp.bin`, whose
# GFXCORE_FAMILY is 18. `_ARCH_FROM_INTELGT_PRODUCT_FAMILY` has nine and none
# were: PRODUCT_FAMILY is only consulted when the two more precise notes are
# absent, and no fixture is missing both. Rotating 19 of the 20 entries left
# the suite green.
#
# The three real zebins cannot be extended to cover the rest -- there is no
# Ponte Vecchio or Lunar Lake binary to commit -- so the note is synthesised
# and the table is driven entry by entry.


#: What ``_ARCH_FROM_GFXCORE`` must say, written out here.
#:
#: Parametrising the tests below over ``_ARCH_FROM_GFXCORE.items()`` was the
#: first attempt and it was circular: rotating the table rotated the
#: expectations with it, and every case still passed. The expected values have
#: to live outside the thing they describe.
_EXPECTED_GFXCORE: dict[int, str] = {
    12: "Gen9",  # IGFX_GEN9_CORE
    15: "Gen11",  # IGFX_GEN11_CORE
    16: "Gen11",  # IGFX_GEN11LP_CORE
    17: "Gen12",  # IGFX_GEN12_CORE
    18: "Gen12",  # IGFX_GEN12LP_CORE -- the one saxpy_tgllp.bin carries
    0x0C05: "XeHP",  # IGFX_XE_HP_CORE
    0x0C07: "XeHPG",  # IGFX_XE_HPG_CORE
    0x0C08: "XeHPC",  # IGFX_XE_HPC_CORE
    0x0C09: "Xe2",  # IGFX_XE2_LPG_CORE
    0x0C0A: "Xe2",  # IGFX_XE2_HPG_CORE
    0x0C0B: "Xe3",  # IGFX_XE3_CORE
}

#: What ``_ARCH_FROM_INTELGT_PRODUCT_FAMILY`` must say. Same reasoning.
_EXPECTED_PRODUCT_FAMILY: dict[int, str] = {
    29: "Gen12",  # IGFX_TIGERLAKE_LP
    1210: "Gen12",  # IGFX_DG1
    1250: "XeHP",  # IGFX_XE_HP_SDV
    1270: "XeHPG",  # IGFX_DG2
    1271: "XeHPC",  # IGFX_PVC
    1272: "XeLPG",  # IGFX_METEORLAKE
    1273: "XeLPG",  # IGFX_ARROWLAKE
    1274: "Xe2",  # IGFX_BMG
    1275: "Xe2",  # IGFX_LUNARLAKE
}


def _elf_note(note_type: int, desc: bytes, owner: bytes = b"IntelGT\x00") -> bytes:
    """One little-endian ELF note. Name and descriptor are 4-byte aligned."""

    def pad4(raw: bytes) -> bytes:
        return raw + b"\x00" * (-len(raw) % 4)

    return struct.pack("<III", len(owner), len(desc), note_type) + pad4(owner) + pad4(desc)


def _zebin_with_notes(notes: list[tuple[int, bytes]]) -> bytes:
    """A zebin carrying *notes* in a real ``.note.intelgt.compat`` section."""

    from tests.test_bounds_discipline import elf64

    section = b".note.intelgt.compat"
    names = b"\x00" + section + b"\x00.shstrtab\x00"
    blob = b"".join(_elf_note(note_type, desc) for note_type, desc in notes)
    sections = [
        {"type": 0},
        {"name": 1, "type": 7, "offset": 64, "size": len(blob)},  # SHT_NOTE
        {"name": 2 + len(section), "type": 3, "offset": 64 + len(blob), "size": len(names)},
    ]
    return elf64(205, 0, sections, shstrndx=2, body=blob + names)


def _arch_of(tmp_path: Path, name: str, notes: list[tuple[int, bytes]]) -> str:
    path = tmp_path / name
    path.write_bytes(_zebin_with_notes(notes))
    blobs = list(ZeBinaryIngestPlugin().extract(path))
    assert len(blobs) == 1, f"{name} yielded {len(blobs)} blobs"
    return blobs[0].target_arch


def test_the_synthetic_note_reaches_the_plugin_at_all(tmp_path: Path) -> None:
    """The builder above must produce a note the plugin actually decodes.

    Every table test below would pass vacuously against a note the plugin
    cannot find -- it would resolve "unknown" for a rotated table and for a
    correct one alike. This asserts the note is parsed and its fields land
    where the plugin reads them.
    """
    path = tmp_path / "note.bin"
    path.write_bytes(
        _zebin_with_notes(
            [
                (NT_INTELGT_PRODUCT_FAMILY, struct.pack("<I", 1270)),
                (NT_INTELGT_GFXCORE_FAMILY, struct.pack("<I", 0x0C07)),
                (NT_INTELGT_ZEBIN_VERSION, b"1.24\x00"),
            ]
        )
    )
    note = list(ZeBinaryIngestPlugin().extract(path))[0].container_metadata["intelgt_note"]
    assert note["product_family"] == 1270
    assert note["gfxcore_family"] == 0x0C07
    assert note["zebin_version"] == "1.24"


@pytest.mark.parametrize(("family", "expected"), sorted(_EXPECTED_GFXCORE.items()))
def test_every_gfxcore_family_entry(tmp_path: Path, family: int, expected: str) -> None:
    """All eleven entries, end to end, not the one a fixture happens to carry."""
    arch = _arch_of(tmp_path, f"gfxcore_{family:04x}.bin", [(NT_INTELGT_GFXCORE_FAMILY, struct.pack("<I", family))])
    assert arch == expected


@pytest.mark.parametrize(("family", "expected"), sorted(_EXPECTED_PRODUCT_FAMILY.items()))
def test_every_product_family_entry(tmp_path: Path, family: int, expected: str) -> None:
    """All nine entries. None of them was asserted before."""
    arch = _arch_of(tmp_path, f"family_{family}.bin", [(NT_INTELGT_PRODUCT_FAMILY, struct.pack("<I", family))])
    assert arch == expected


def test_the_tables_hold_exactly_the_entries_these_tests_cover() -> None:
    """No entry may be added, removed or moved without this file saying so.

    The per-entry tests above only run over the keys listed here, so a new
    table entry would otherwise arrive untested. An entry that is genuinely
    new belongs in ``_EXPECTED_*`` with the binary it was read off named in the
    commit.
    """
    assert _ARCH_FROM_GFXCORE == _EXPECTED_GFXCORE
    assert _ARCH_FROM_INTELGT_PRODUCT_FAMILY == _EXPECTED_PRODUCT_FAMILY


@pytest.mark.parametrize("family", [0, 1, 7, 999, 4242, 0xFFFF])
def test_a_family_outside_the_tables_is_unknown(tmp_path: Path, family: int) -> None:
    """A family the tables do not list yields no answer rather than a near one.

    The comment on ``_ARCH_FROM_INTELGT_PRODUCT_FAMILY`` promises exactly this,
    and nothing checked it. Guessing the neighbouring generation is how the
    deleted ``e_flags`` table came to report Gen9 for Tiger Lake.
    """
    assert family not in _ARCH_FROM_GFXCORE
    assert family not in _ARCH_FROM_INTELGT_PRODUCT_FAMILY
    arch = _arch_of(
        tmp_path,
        f"unlisted_{family}.bin",
        [
            (NT_INTELGT_GFXCORE_FAMILY, struct.pack("<I", family)),
            (NT_INTELGT_PRODUCT_FAMILY, struct.pack("<I", family)),
        ],
    )
    assert arch == "unknown"


def test_product_config_outranks_both_tables(tmp_path: Path) -> None:
    """The precedence the module docstring states, asserted where it matters.

    IGC stamps Meteor Lake and DG2 with the same GFXCORE_FAMILY, so the GMD id
    is the only note that separates Xe-LPG from Xe-HPG. A note carrying both
    must resolve through the GMD id.
    """
    mtl_gmd = (12 << 22) | (70 << 14) | 4  # 12.70.4 -- Meteor Lake
    arch = _arch_of(
        tmp_path,
        "mtl.bin",
        [
            (NT_INTELGT_PRODUCT_CONFIG, struct.pack("<I", mtl_gmd)),
            (NT_INTELGT_GFXCORE_FAMILY, struct.pack("<I", 0x0C07)),  # says XeHPG
        ],
    )
    assert arch == "XeLPG", "GFXCORE_FAMILY was consulted ahead of PRODUCT_CONFIG"


def test_gfxcore_family_outranks_product_family(tmp_path: Path) -> None:
    """The other half of the ordering, so neither table can quietly move."""
    arch = _arch_of(
        tmp_path,
        "ordering.bin",
        [
            (NT_INTELGT_GFXCORE_FAMILY, struct.pack("<I", 0x0C08)),  # XeHPC
            (NT_INTELGT_PRODUCT_FAMILY, struct.pack("<I", 29)),  # Gen12
        ],
    )
    assert arch == "XeHPC"
