# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""``ar`` static archives, whose members carry the same GPU code as the .so.

Shared objects were read and static archives were not, so an archive's cubins
came back empty, and nothing said the format was simply unsupported.
"""

from __future__ import annotations

import collections
import struct
from pathlib import Path

import pytest

from gpu_extract import extract_blobs
from gpu_extract.plugins.ar_archive import AR_MAGIC, ArArchiveIngestPlugin

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "cubins"
FIXTURE = "multiarch_cuda13.a"

# $ nvcc --compress-mode=size -c -gencode ...{75,80,90a} a.cu b.cu
# $ ar rcs multiarch_cuda13.a ar_a.o ar_b.o
# $ cuobjdump -lelf multiarch_cuda13.a | ...   ->  2 sm_75 / 2 sm_80 / 2 sm_90a
GROUND_TRUTH = {"sm_75": 2, "sm_80": 2, "sm_90a": 2}


def _require() -> Path:
    path = FIXTURES / FIXTURE
    if not path.exists():
        pytest.skip(f"missing committed fixture: {path}")
    return path


def _ar_member(name: bytes, payload: bytes) -> bytes:
    """One archive member, padded to an even boundary as the format requires."""
    header = (
        name.ljust(16)
        + b"0".ljust(12)
        + b"0".ljust(6)
        + b"0".ljust(6)
        + b"100644".ljust(8)
        + str(len(payload)).encode().ljust(10)
        + b"\x60\x0a"
    )
    return header + payload + (b"\n" if len(payload) % 2 else b"")


class TestRealArchive:
    def test_blob_count_matches_cuobjdump(self) -> None:
        assert len(list(extract_blobs(_require()))) == sum(GROUND_TRUTH.values()) == 6

    def test_arch_labels_match_cuobjdump(self) -> None:
        got = collections.Counter(b.target_arch for b in extract_blobs(_require()))
        assert got == GROUND_TRUTH

    def test_both_members_are_walked(self) -> None:
        """One member is the shape that would pass if the walk stopped early --
        the stride has to re-align past the member's pad byte or the next
        header lands one byte off and the rest of the archive is lost.
        """
        members = {b.extraction_path[1] for b in extract_blobs(_require())}
        assert members == {"ar_a.o", "ar_b.o"}, f"walked {sorted(members)}"

    def test_the_member_name_reaches_the_extraction_path(self) -> None:
        """Provenance has to name the object, not just the archive: an archive
        name alone is not a useful thing to point an analyst at.
        """
        for blob in extract_blobs(_require()):
            assert blob.extraction_path[0] == FIXTURE
            assert blob.extraction_path[1].endswith(".o")
            assert blob.source_artifact.name == FIXTURE


class TestArchiveHandling:
    def test_detection_is_by_magic_not_extension(self, tmp_path: Path) -> None:
        plugin = ArArchiveIngestPlugin()
        real = _require().read_bytes()
        assert plugin.detect(tmp_path / "x.a", real[:64]) is True
        # An archive under another name is still an archive...
        assert plugin.detect(tmp_path / "x.bin", real[:64]) is True
        # ...and a .a that is not one is refused.
        assert plugin.detect(tmp_path / "x.a", b"\x7fELF" + bytes(60)) is False

    def test_non_elf_members_are_skipped_quietly(self, tmp_path: Path) -> None:
        archive = tmp_path / "mixed.a"
        archive.write_bytes(
            AR_MAGIC + _ar_member(b"notes.txt/", b"this is not an object file\n") + _ar_member(b"empty.o/", b"")
        )
        assert list(extract_blobs(archive)) == []

    def test_a_member_running_past_the_end_stops_the_walk(self, tmp_path: Path) -> None:
        """The size field is a number the input chose. Read as a slice it is
        forgiving in exactly the wrong way -- the same defect the host ELF,
        PE and Mach-O readers were each hardened against.
        """
        payload = b"\x7fELF" + bytes(200)
        member = _ar_member(b"big.o/", payload)
        # Re-stamp the size field to claim far more than the file holds.
        broken = bytearray(AR_MAGIC + member)
        start = len(AR_MAGIC) + 48
        broken[start : start + 10] = b"99999999  "
        archive = tmp_path / "short.a"
        archive.write_bytes(bytes(broken))
        assert list(extract_blobs(archive)) == []

    def test_a_truncated_header_ends_the_walk(self, tmp_path: Path) -> None:
        archive = tmp_path / "trunc.a"
        archive.write_bytes(AR_MAGIC + b"short")
        assert list(extract_blobs(archive)) == []

    def test_a_header_without_its_terminator_stops(self, tmp_path: Path) -> None:
        member = bytearray(_ar_member(b"x.o/", b"\x7fELF" + bytes(100)))
        member[58:60] = b"XX"  # the 0x60 0x0a terminator
        archive = tmp_path / "bad.a"
        archive.write_bytes(AR_MAGIC + bytes(member))
        assert list(extract_blobs(archive)) == []

    def test_the_symbol_table_member_is_not_treated_as_an_object(self, tmp_path: Path) -> None:
        archive = tmp_path / "sym.a"
        archive.write_bytes(AR_MAGIC + _ar_member(b"/", struct.pack(">I", 0) + bytes(16)))
        assert list(extract_blobs(archive)) == []

    def test_gnu_long_names_resolve_against_the_string_table(self, tmp_path: Path) -> None:
        """A member called ``/12`` is a pointer into the ``//`` table. Without
        resolving it the extraction path names an offset instead of an object.
        """
        source = _require().read_bytes()
        # Lift a real ELF member out of the committed archive.
        offset = source.find(b"\x7fELF")
        assert offset != -1
        size = int(source[offset - 12 : offset - 2].decode().strip())
        elf = source[offset : offset + size]

        long_name = b"a_very_long_member_name_beyond_sixteen.o/\n"
        archive = tmp_path / "gnu.a"
        archive.write_bytes(AR_MAGIC + _ar_member(b"//", long_name) + _ar_member(b"/0", elf))
        blobs = list(extract_blobs(archive))
        assert blobs, "the long-named member yielded nothing"
        assert blobs[0].extraction_path[1] == "a_very_long_member_name_beyond_sixteen.o"

    def test_a_zero_size_member_does_not_stall_the_walk(self, tmp_path: Path) -> None:
        """A zero-length member advances by the header alone; treating it as
        no progress would hang, and skipping the re-align would desync.
        """
        source = _require().read_bytes()
        offset = source.find(b"\x7fELF")
        size = int(source[offset - 12 : offset - 2].decode().strip())
        elf = source[offset : offset + size]
        archive = tmp_path / "zero.a"
        archive.write_bytes(AR_MAGIC + _ar_member(b"empty.o/", b"") + _ar_member(b"real.o/", elf))
        assert list(extract_blobs(archive)), "the member after a zero-length one was lost"
