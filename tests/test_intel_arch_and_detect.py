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

from gpu_extract.plugins.ze_binary import ZeBinaryIngestPlugin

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
