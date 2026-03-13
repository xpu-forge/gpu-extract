# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pin the AMD e_flags->target table against real code objects.

The table this guards was once wrong for half the corpus -- the GFX8 block was
shifted by two and the GFX9 range sat where GFX11 actually lives, so 0x40
(gfx940, a CDNA3 datacenter part) decoded as gfx1101, an RDNA3 consumer one.
Nothing caught it because the HSA-note override corrected the answer on most
files, so the broken table only surfaced when the note was absent.

This asserts the table directly, with no override in the way.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import pytest

from gpu_extract.plugins.amd_offload import _AMDGPU_MACH_TO_GFX

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _named_objects() -> list[tuple[Path, str]]:
    """Real code objects whose filename states their target."""

    found = []
    for path in sorted(FIXTURES.rglob("*.co")) + sorted(FIXTURES.rglob("*.hsaco")):
        match = re.search(r"gfx(\d+[a-z]*)", path.name)
        if match is None:
            continue
        raw = path.read_bytes()
        if raw[:4] != b"\x7fELF":
            continue  # some .co in the wild are msgpack library files, not ELF
        found.append((path, "gfx" + match.group(1)))
    return found


def test_table_matches_every_named_fixture() -> None:
    objects = _named_objects()
    if not objects:
        pytest.skip("no target-named AMD fixtures available")

    wrong = []
    for path, expected in objects:
        mach = struct.unpack_from("<I", path.read_bytes(), 48)[0] & 0xFF
        got = _AMDGPU_MACH_TO_GFX.get(mach)
        if got != expected:
            wrong.append(f"{path.name}: e_flags mach 0x{mach:02x} -> {got!r}, expected {expected!r}")

    assert not wrong, "e_flags table disagrees with the corpus:\n  " + "\n  ".join(wrong)


def test_table_has_no_duplicate_targets() -> None:
    """Two mach values mapping to one target means one of them is a guess."""

    seen: dict[str, int] = {}
    dupes = []
    for mach, target in _AMDGPU_MACH_TO_GFX.items():
        if target in seen:
            dupes.append(f"{target} claimed by both 0x{seen[target]:02x} and 0x{mach:02x}")
        seen[target] = mach
    assert not dupes, "duplicate targets in the mach table:\n  " + "\n  ".join(dupes)
