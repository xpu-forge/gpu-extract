# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pin the AMD e_flags->target table.

The table this guards was once wrong for half the corpus -- the GFX8 block was
shifted by two and the GFX9 range sat where GFX11 actually lives, so 0x40
(gfx940, a CDNA3 datacenter part) decoded as gfx1101, an RDNA3 consumer one.
Nothing caught it because the HSA-note override corrected the answer on most
files, so the broken table only surfaced when the note was absent.

Two tests guard it, and they are not the same kind of thing:

``test_table_agrees_with_every_amd_object_in_the_corpus``
    Real evidence, and it covers **three** of the table's 38 entries -- 0x2c,
    0x40 and 0x41. Those are the only mach values any committed fixture
    actually carries. This is the test that can find the table wrong; it just
    cannot look at most of it.

``test_table_is_the_reviewed_mapping``
    A golden copy of all 38 entries. It is a change detector, not independent
    evidence: it proves only that nobody edited the table without editing this
    file too. That is exactly what was missing before -- mutation testing
    rotated 32 of the 38 entries with the suite green, including shifts
    confined to one GFX block, which is the shape of the original bug.

The earlier version of this file globbed for fixtures whose filename names
their target and asserted only those. Two committed fixtures qualified, and
the glob returned an empty list -- and ``pytest.skip``ped -- if they were ever
renamed. It claimed to pin the table "against the corpus so it cannot drift
again"; it pinned two entries and could silently pin none.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import pytest

import gpu_extract
from gpu_extract.plugins.amd_offload import _AMDGPU_MACH_TO_GFX, EM_AMDGPU

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

ELF_MAGIC = b"\x7fELF"

#: The mach values some committed fixture actually carries. Asserted so this
#: file cannot quietly stop testing anything -- a rename or a deleted fixture
#: fails here rather than shrinking the evidence to nothing.
_EXPECTED_CORPUS_MACH = {0x2C, 0x40, 0x41}

#: Every entry of ``_AMDGPU_MACH_TO_GFX``, copied out deliberately.
#:
#: Editing the table without editing this dict is the drift these tests exist
#: to stop, so a legitimate addition (a new GFX target) means adding it here
#: too, with the code object it was read off named in the commit.
#:
#: 0x22 through 0x3f, and 0x42, were checked against
#: ``llvm/BinaryFormat/ELF.h``'s ``EF_AMDGPU_MACH_AMDGCN_*`` enumeration and
#: agree with it name for name. The header is not read at run time -- it is not
#: a dependency of this package and CI runners need not have LLVM installed --
#: so this remains a golden copy; the check is recorded here rather than
#: performed. 0x40, 0x41 and 0x4b-0x4c postdate that header and rest on the
#: corpus and on ROCm's own naming.
_REVIEWED_MAPPING: dict[int, str] = {
    0x22: "gfx700",
    0x23: "gfx701",
    0x24: "gfx702",
    0x25: "gfx703",
    0x26: "gfx704",
    0x28: "gfx801",
    0x29: "gfx802",
    0x2A: "gfx803",
    0x2B: "gfx810",
    0x2C: "gfx900",
    0x2D: "gfx902",
    0x2E: "gfx904",
    0x2F: "gfx906",
    0x30: "gfx908",
    0x31: "gfx909",
    0x32: "gfx90c",
    0x33: "gfx1010",
    0x34: "gfx1011",
    0x35: "gfx1012",
    0x36: "gfx1030",
    0x37: "gfx1031",
    0x38: "gfx1032",
    0x39: "gfx1033",
    0x3B: "gfx705",
    0x3C: "gfx805",
    0x3D: "gfx1035",
    0x3E: "gfx1034",
    0x3F: "gfx90a",
    0x40: "gfx940",
    0x41: "gfx1100",
    0x42: "gfx1013",
    0x43: "gfx1150",
    0x44: "gfx1103",
    0x45: "gfx1036",
    0x46: "gfx1101",
    0x47: "gfx1102",
    0x4B: "gfx941",
    0x4C: "gfx942",
}


class _AmdObject:
    """One AMD code object found in the corpus, and what names its target."""

    def __init__(self, origin: str, raw: bytes, expected: str, basis: str) -> None:
        self.origin = origin
        self.mach = struct.unpack_from("<I", raw, 48)[0] & 0xFF
        self.expected = expected
        self.basis = basis

    def __repr__(self) -> str:  # pragma: no cover -- failure messages only
        return f"{self.origin} (mach 0x{self.mach:02x}, {self.basis} says {self.expected})"


def _target_from_triple(triple: str) -> str:
    """``amdgcn-amd-amdhsa--gfx90a:xnack+`` -> ``gfx90a``."""

    return triple.rsplit("--", 1)[-1].partition(":")[0].strip()


def _corpus_objects() -> list[_AmdObject]:
    """Every AMD code object reachable from ``fixtures/``, with its true target.

    Two independent sources name the target, and both are used:

    * the HSA metadata note inside the object, which is what the plugin trusts
      over ``e_flags`` and is therefore evidence the table can be checked
      against;
    * the fixture's filename, for the objects built without a note.

    Objects are collected through the plugins rather than by globbing ``*.co``,
    so the ones embedded in a host ELF or a clang offload bundle count too.
    That is how ``0x2c`` (gfx900) enters the evidence at all -- it exists only
    inside ``host_elf/hip_fat_binary``.
    """

    found: list[_AmdObject] = []
    for path in sorted(p for p in FIXTURES.rglob("*") if p.is_file() and p.suffix != ".py"):
        head = path.open("rb").read(gpu_extract.DETECT_HEAD_BYTES)
        for plugin in gpu_extract.iter_plugins():
            try:
                if not plugin.detect(path, head):
                    continue
                blobs = list(plugin.extract(path))
            except gpu_extract.ExtractError:
                continue
            for blob in blobs:
                raw = blob.raw_bytes
                if len(raw) < 52 or raw[:4] != ELF_MAGIC:
                    continue
                if struct.unpack_from("<H", raw, 18)[0] != EM_AMDGPU:
                    continue
                origin = f"{path.relative_to(FIXTURES)}::{plugin.name}"

                hsa = blob.container_metadata.get("hsa")
                triple = hsa.get("amdhsa.target") if isinstance(hsa, dict) else None
                if isinstance(triple, str) and "--" in triple:
                    found.append(_AmdObject(origin, raw, _target_from_triple(triple), "its HSA note"))
                    continue

                match = re.search(r"gfx(\d+[a-z]*)", path.name)
                if match is not None:
                    found.append(_AmdObject(origin, raw, "gfx" + match.group(1), "its filename"))
    return found


@pytest.fixture(scope="module")
def corpus() -> list[_AmdObject]:
    return _corpus_objects()


def test_the_corpus_still_carries_the_evidence_it_is_supposed_to(corpus: list[_AmdObject]) -> None:
    """The evidence must not be able to vanish without a failure.

    The previous version of this test skipped when its glob came back empty,
    so deleting or renaming the two fixtures it read would have left the table
    unchecked and the suite green.
    """

    assert corpus, "no AMD code objects found under fixtures/"
    covered = {obj.mach for obj in corpus}
    missing = _EXPECTED_CORPUS_MACH - covered
    assert not missing, "fixtures no longer supply e_flags mach " + ", ".join(f"0x{m:02x}" for m in sorted(missing))


def test_table_agrees_with_every_amd_object_in_the_corpus(corpus: list[_AmdObject]) -> None:
    """Real evidence. Covers the three mach values the fixtures carry.

    ``0x2c`` is the one that matters most: it sits in the GFX9 block, which is
    where the original bug put GFX11.
    """

    wrong = [
        f"{obj}: table says {_AMDGPU_MACH_TO_GFX.get(obj.mach)!r}, {obj.basis} says {obj.expected!r}"
        for obj in corpus
        if _AMDGPU_MACH_TO_GFX.get(obj.mach) != obj.expected
    ]
    assert not wrong, "e_flags table disagrees with the corpus:\n  " + "\n  ".join(wrong)


def test_table_is_the_reviewed_mapping() -> None:
    """All 38 entries, so no entry can rotate unnoticed.

    This is a change detector and nothing more. It cannot tell you the table is
    *right* -- only ``test_table_agrees_with_every_amd_object_in_the_corpus``
    can do that, and only for the three entries the fixtures reach. What it
    stops is the failure that actually happened: entries moving within a block
    with every test still green.
    """

    assert _AMDGPU_MACH_TO_GFX == _REVIEWED_MAPPING


def test_table_has_no_duplicate_targets() -> None:
    """Two mach values mapping to one target means one of them is a guess."""

    seen: dict[str, int] = {}
    dupes = []
    for mach, target in _AMDGPU_MACH_TO_GFX.items():
        if target in seen:
            dupes.append(f"{target} claimed by both 0x{seen[target]:02x} and 0x{mach:02x}")
        seen[target] = mach
    assert not dupes, "duplicate targets in the mach table:\n  " + "\n  ".join(dupes)
