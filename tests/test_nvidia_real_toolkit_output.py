# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regressions pinned to *real* toolkit output, not to synthesised headers.

Every NVIDIA defect these tests cover shared one cause: the code was checked
against fixtures built from the same assumption as the code itself.  The cubin
parser was exercised by ``make_cubin(e_flags=0x50)`` and by six committed
cubins that were all the same, older, ``e_flags`` layout -- so "the low byte is
the SM version" was never once tested against a toolkit that does something
else.  It reported ``sm_4`` for every CUDA 13 cubin from sm_75 to sm_90a, A100
and H100 among them, and no test could have noticed.

So these tests do not construct anything.  They read files nvcc 13.0 actually
emitted and assert what ``cuobjdump`` actually says about them.  The ground
truth is quoted in each test from the command that produced it.
"""

from __future__ import annotations

import collections
from pathlib import Path

import pytest

from gpu_extract import extract_blobs
from gpu_extract.plugins.cubin import CubinIngestPlugin
from gpu_extract.plugins.fatbin import FatbinIngestPlugin

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "cubins"


def _require(name: str) -> Path:
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"missing committed fixture: {path}")
    return path


# ---------------------------------------------------------------------------
# 1. The CUDA 13 e_flags layout
# ---------------------------------------------------------------------------


class TestCuda13ArchLayout:
    """``nvcc 13.0`` marks pre-Blackwell targets with a low byte of 0x04.

    The parser knew 0x02 and 0x0a, drawn from CUDA 12, and enumerated them.
    0x04 fell through to the legacy branch, which returns the low byte as the
    SM version -- hence ``sm_4``.  The fix is a range test rather than a longer
    list, so a marker nobody has seen yet still routes correctly.
    """

    # $ nvcc -cubin -arch=sm_80 -o saxpy_cuda13_sm80.cubin k.cu   (nvcc 13.0.88)
    # $ cuobjdump -elf saxpy_cuda13_sm80.cubin | grep -o '\-arch sm_[0-9a-f]*'
    # -arch sm_80
    @pytest.mark.parametrize(
        ("fixture", "expected"),
        [
            ("saxpy_cuda13_sm80.cubin", "sm_80"),
            ("saxpy_cuda13_sm90a.cubin", "sm_90a"),
            ("saxpy_cuda13_sm100.cubin", "sm_100"),
        ],
    )
    def test_arch_matches_the_toolkit_that_emitted_it(self, fixture: str, expected: str) -> None:
        blobs = list(CubinIngestPlugin().extract(_require(fixture)))
        assert len(blobs) == 1
        assert blobs[0].target_arch == expected

    def test_no_fixture_decodes_to_a_marker_byte(self) -> None:
        """The specific shape of the bug: an ``e_flags`` format marker being
        reported as though it were the architecture.
        """
        for fixture in ("saxpy_cuda13_sm80.cubin", "saxpy_cuda13_sm90a.cubin"):
            arch = next(iter(CubinIngestPlugin().extract(_require(fixture)))).target_arch
            assert arch not in {"sm_2", "sm_4", "sm_10"}, f"{fixture} decoded a marker byte as an architecture"

    def test_arch_variant_survives_identical_flags(self) -> None:
        """sm_90 and sm_90a are *byte-identical* in ``e_flags`` under CUDA 13.

        The suffix is only recoverable from the ``.note.nv.tkinfo`` note, which
        is where cuobjdump gets it.  Without reading it the parser cannot do
        better than the base architecture -- so this is the test that fails if
        the note lookup is ever dropped as redundant.
        """
        import struct

        a = _require("saxpy_cuda13_sm90a.cubin").read_bytes()
        assert (
            struct.unpack_from("<I", a, 48)[0] == 0x06005A04
        ), "fixture is no longer the CUDA 13 layout this test is about"
        assert next(iter(CubinIngestPlugin().extract(_require("saxpy_cuda13_sm90a.cubin")))).target_arch == "sm_90a"

    def test_an_implausible_sm_is_reported_as_unknown(self, tmp_path: Path) -> None:
        """Neither layout can tell on its own that it read a corrupt header.
        A number outside the range NVIDIA ships is not an architecture, and
        coining one (``sm_4``) is worse than admitting ignorance.

        Written under ``tmp_path``: an earlier draft put it beside the real
        fixtures, where ``test_matrix_covers_every_binary_fixture`` scans every
        file on disk and would have failed on the leftover if this test ever
        died between the write and the unlink.
        """
        raw = bytearray(_require("saxpy_cuda13_sm80.cubin").read_bytes())
        raw[48:52] = (0x06000004).to_bytes(4, "little")  # marker 0x04, SM byte 0
        path = tmp_path / "corrupt.cubin"
        path.write_bytes(bytes(raw))
        blobs = list(CubinIngestPlugin().extract(path))
        assert blobs and blobs[0].target_arch == "unknown"

    def test_pre_maxwell_architectures_still_decode(self) -> None:
        """Fermi and Kepler are below sm_50.

        The first fix for the CUDA 13 bug discriminated layouts with
        ``low_byte >= 50``, justified by "NVIDIA has never shipped an SM below
        50".  Fermi is sm_20 and Kepler is sm_30, so that was false, and it
        turned every pre-Maxwell cubin into ``unknown`` -- trading one wrong
        answer for a different one.  No such cubin is committed here, so the header
        is synthesised; what it pins
        is the discriminator, which is the part that was wrong.
        """
        import struct

        from gpu_extract.plugins.cubin import CubinIngestPlugin as _Plugin

        def header(sm: int) -> bytes:
            raw = bytearray(64)
            raw[0:4] = b"\x7fELF"
            raw[4], raw[5], raw[6] = 2, 1, 1
            struct.pack_into("<H", raw, 16, 1)
            struct.pack_into("<H", raw, 18, 190)  # EM_CUDA
            struct.pack_into("<I", raw, 48, 0x00050000 | (0x05 << 8) | sm)
            struct.pack_into("<H", raw, 58, 64)
            return bytes(raw)

        for sm in (20, 21, 30, 35, 37, 50, 75, 90):
            assert _Plugin()._parse_sm_version(header(sm))[0] == sm, f"sm_{sm} no longer decodes"


# ---------------------------------------------------------------------------
# 2. Multi-container, zstd-compressed fatbins
# ---------------------------------------------------------------------------


class TestCuda13Fatbin:
    """A ``.nv_fatbin`` is a *sequence* of containers, and CUDA 13 compresses.

    Two independent bugs met here.  The walk read the container at offset 0 and
    stopped, losing every later container.  And
    every ELF entry in a CUDA 13 fatbin is a zstd frame, which the entry parser
    rejected for not starting with an ELF magic.  Neither was visible from a corpus of uncompressed single-container
    fixtures.
    """

    FIXTURE = "multiarch_cuda13.fatbin"

    # $ nvcc --compress-mode=size -c -gencode ...{75,80,90a,120} a.cu b.cu
    # $ nvcc -shared -o libmulti.so a.o b.o   (then: the .nv_fatbin section)
    # $ cuobjdump -lelf multiarch_cuda13.fatbin | ...
    #       3 sm_75 / 2 sm_80 / 2 sm_90a / 2 sm_120
    GROUND_TRUTH = {"sm_75": 3, "sm_80": 2, "sm_90a": 2, "sm_120": 2}

    @pytest.fixture()
    def blobs(self) -> list:
        return list(FatbinIngestPlugin().extract(_require(self.FIXTURE)))

    def test_every_container_is_walked(self, blobs: list) -> None:
        containers = {b.container_metadata["fatbin_container_index"] for b in blobs}
        assert containers == {0, 1, 2}, f"the fixture holds three fatbin containers; walked {sorted(containers)}"

    def test_blob_count_matches_cuobjdump(self, blobs: list) -> None:
        assert len(blobs) == sum(self.GROUND_TRUTH.values()) == 9

    def test_arch_labels_match_cuobjdump(self, blobs: list) -> None:
        assert collections.Counter(b.target_arch for b in blobs) == self.GROUND_TRUTH

    def test_compressed_entries_are_inflated_to_real_elfs(self, blobs: list) -> None:
        compressed = [b for b in blobs if b.container_metadata["fatbin_compressed"]]
        assert len(compressed) == 8, "the fixture was built with --compress-mode=size"
        for b in compressed:
            assert b.raw_bytes[:4] == b"\x7fELF", "a compressed entry did not inflate to an ELF"

    def test_the_arch_variant_bit_is_read_from_the_entry_header(self, blobs: list) -> None:
        """CUDA 13 leaves sm_90 and sm_90a identical in the cubin's own
        ``e_flags``, so the fatbin path cannot recover the suffix from the
        payload.  It comes from bit 0x100000 of the entry word at +0x28.
        """
        variants = [b for b in blobs if b.container_metadata["fatbin_arch_variant"]]
        assert len(variants) == 2
        assert {b.target_arch for b in variants} == {"sm_90a"}


# ---------------------------------------------------------------------------
# 3. The public API agrees with the plugins
# ---------------------------------------------------------------------------


def test_extract_blobs_reports_the_same_thing() -> None:
    """The bugs above were only ever visible through the public entry point,
    which is what a caller uses and what the corpus never exercised.
    """
    blobs = list(extract_blobs(_require("multiarch_cuda13.fatbin")))
    assert collections.Counter(b.target_arch for b in blobs) == TestCuda13Fatbin.GROUND_TRUTH


class TestZstdFraming:
    """A fatbin entry's payload size is *padded*, and frames can repeat.

    Two wrong implementations shipped through this in one sitting, in opposite
    directions, so the framings are pinned individually rather than left to the
    committed fixture (which happens to hold only the single-frame case).
    """

    ELF = b"\x7fELF" + bytes(2108)

    @staticmethod
    def _compress(*parts: bytes) -> bytes:
        zstandard = pytest.importorskip("zstandard")
        compressor = zstandard.ZstdCompressor()
        return b"".join(compressor.compress(part) for part in parts)

    @pytest.mark.parametrize(
        "framing",
        ["single", "single_padded", "multi", "multi_padded"],
    )
    def test_every_framing_inflates_completely(self, framing: str) -> None:
        half = len(self.ELF) // 2
        payload = {
            # ``decompress()`` handles this one and nothing else.
            "single": lambda: self._compress(self.ELF),
            # The padding is why ``read_across_frames=True`` fails: it runs off
            # the end of the frame and dies on the padding bytes.
            "single_padded": lambda: self._compress(self.ELF) + bytes(64),
            # The repeat is why plain ``decompress()`` fails: it stops after
            # the first frame and returns a truncated cubin that still starts
            # with an ELF magic, so nothing downstream notices.
            "multi": lambda: self._compress(self.ELF[:half], self.ELF[half:]),
            "multi_padded": lambda: self._compress(self.ELF[:half], self.ELF[half:]) + bytes(32),
        }[framing]()

        out = FatbinIngestPlugin()._decompress_payload(payload, 0, 0)
        assert out is not None, f"{framing} payload was rejected outright"
        assert len(out) == len(self.ELF), f"{framing} payload inflated to {len(out)}, not {len(self.ELF)}"
        assert out == self.ELF

    def test_a_declared_size_that_disagrees_is_refused(self) -> None:
        """The header and the frame describing different numbers is the shape
        a doctored entry takes; neither is then trustworthy.
        """
        payload = self._compress(self.ELF)
        assert FatbinIngestPlugin()._decompress_payload(payload, 0, len(self.ELF)) == self.ELF
        assert FatbinIngestPlugin()._decompress_payload(payload, 0, len(self.ELF) + 1) is None

    def test_an_amplification_bomb_is_refused(self) -> None:
        zstandard = pytest.importorskip("zstandard")
        bomb = zstandard.ZstdCompressor().compress(bytes(600 * 1024 * 1024))
        assert FatbinIngestPlugin()._decompress_payload(bomb, 0, 0) is None
