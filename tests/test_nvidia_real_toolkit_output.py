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


# ---------------------------------------------------------------------------
# 4. CUDA 11/12 fatbins: LZ4-compressed entries
# ---------------------------------------------------------------------------


class TestCuda12Fatbin:
    """CUDA 11.x and 12.x compress fatbin entries with LZ4, not zstd.

    An LZ4 block usually opens with a literal run, so its first byte is a
    token and the next four are the ELF magic.  The entry parser used to treat
    that token as a "framing byte", skip it, and emit the compressed stream as
    a cubin, so every LZ4-compressed entry came out
    as unreadable LZ4 that claimed to be ELF.  Every committed fixture was
    either CUDA 13 (zstd) or uncompressed, so nothing could notice.
    """

    FIXTURE = "multiarch_cuda12.fatbin"

    # $ nvcc -Xfatbin=-compress-all -Xcompiler -fPIC \
    #       -gencode ...{60,75,80,90a} -c a.cu / b.cu      (nvcc 12.4.131)
    # $ nvcc -shared -o libmulti12.so a.o b.o   (then: the .nv_fatbin section)
    # $ cuobjdump -xelf all multiarch_cuda12.fatbin && sha256sum *.cubin
    GROUND_TRUTH = {
        "a41c0d2404d419c730c2d3e7c0ff6cc040028e9f23ff3fd07fb0d40a232b49d3": "sm_52",
        "45b0e4796e00cb2420eb8c6576af22a2a9fc83947cef3291d5b1fd5d06ac7897": "sm_60",
        "13eb77dcc500b8b5c02f20191d4c9b91e717d0ef2800b74c32ea7cabb59c46aa": "sm_75",
        "c7865b6f4a40734d0b3e498bd48af529d7ea089ecb318764019eba55cfd569a0": "sm_80",
        "bcd5596d620adb47cc4037e92f76ee1d3769ba6a4e0c394ec965aab67901db12": "sm_90a",
        "e06e11e5ab19eedbae53146199d3b76f724e5ae65b5d470968f4ec8230e3fe85": "sm_60",
        "f136da19196ff18757bd435ef63a387e775d57d51c41468c38022650af3c4693": "sm_75",
        "9ce5707e1c1876ad2c86f6b24bc24d680a16f9dd90391735cb54fbb522584354": "sm_80",
        "4ed78836cc66b1db9d3fccd9fe88bf4edc2050fbfdffc6e19e12f9226e860024": "sm_90a",
    }

    @pytest.fixture()
    def blobs(self) -> list:
        return list(FatbinIngestPlugin().extract(_require(self.FIXTURE)))

    def test_every_cubin_is_byte_identical_to_cuobjdump(self, blobs: list) -> None:
        import hashlib

        got = {hashlib.sha256(b.raw_bytes).hexdigest(): b.target_arch for b in blobs}
        assert got == self.GROUND_TRUTH

    def test_the_lz4_entries_are_recorded_as_such(self, blobs: list) -> None:
        compressions = collections.Counter(b.container_metadata["fatbin_compression"] for b in blobs)
        # The sm_52 entry is the device-link stub, which nvcc leaves uncompressed.
        assert compressions == {"lz4": 8, None: 1}
        assert all(
            b.container_metadata["fatbin_compressed"] == (b.container_metadata["fatbin_compression"] is not None)
            for b in blobs
        )

    def test_extract_blobs_reports_the_same_thing(self) -> None:
        blobs = list(extract_blobs(_require(self.FIXTURE)))
        assert collections.Counter(b.target_arch for b in blobs) == collections.Counter(self.GROUND_TRUTH.values())


def _lz4_fatbin(payload: bytes, *, block_size: int, declared: int, flags: int = 0x2011) -> bytes:
    """One container holding one ELF entry laid out the way nvcc 12 writes it."""
    import struct

    header_size = 72
    entry = bytearray(header_size)
    struct.pack_into("<HHIQ", entry, 0, 2, 0x101, header_size, len(payload))
    struct.pack_into("<I", entry, 0x10, block_size)
    struct.pack_into("<I", entry, 0x1C, 80)
    struct.pack_into("<Q", entry, 0x28, flags)
    struct.pack_into("<Q", entry, 0x38, declared)
    body = bytes(entry) + payload
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body


class TestLz4Entries:
    """The header sizes an LZ4 entry depends on are pinned one at a time."""

    ELF = b"\x7fELF" + bytes(range(256)) * 8

    @staticmethod
    def _block(data: bytes) -> bytes:
        lz4_block = pytest.importorskip("lz4.block")
        return lz4_block.compress(data, store_size=False)

    def _extract(self, tmp_path: Path, blob: bytes) -> list:
        path = tmp_path / "e.fatbin"
        path.write_bytes(blob)
        return list(FatbinIngestPlugin().extract(path))

    def test_a_padded_block_inflates_completely(self, tmp_path: Path) -> None:
        block = self._block(self.ELF)
        blobs = self._extract(tmp_path, _lz4_fatbin(block + bytes(7), block_size=len(block), declared=len(self.ELF)))
        assert [b.raw_bytes for b in blobs] == [self.ELF]
        assert blobs[0].target_arch == "sm_80"

    def test_a_declared_size_that_disagrees_is_refused(self, tmp_path: Path) -> None:
        block = self._block(self.ELF)
        assert self._extract(tmp_path, _lz4_fatbin(block, block_size=len(block), declared=len(self.ELF) + 1)) == []

    def test_a_block_size_past_the_payload_is_refused(self, tmp_path: Path) -> None:
        block = self._block(self.ELF)
        assert self._extract(tmp_path, _lz4_fatbin(block, block_size=len(block) + 1, declared=len(self.ELF))) == []

    def test_an_amplification_bomb_is_refused_before_allocating(self, tmp_path: Path) -> None:
        block = self._block(self.ELF)
        assert self._extract(tmp_path, _lz4_fatbin(block, block_size=len(block), declared=1 << 40)) == []

    def test_compressed_bytes_are_never_passed_off_as_a_cubin(self, tmp_path: Path) -> None:
        """The old failure, directly: an LZ4 block behind its token byte looks
        like an ELF one byte in.  Without the LZ4 flag it must be refused, not
        trimmed and emitted.
        """
        # A short literal run, as in a real cubin header: one token byte, then
        # the magic.  (A run of 15 or more adds length bytes after the token.)
        block = self._block(b"\x7fELF\x02\x01\x013\x07" + bytes(4000))
        assert block[1:5] == b"\x7fELF", "the literal run should put the magic right after the token"
        # Padded as nvcc pads, so the payload clears the minimum ELF size.
        assert self._extract(tmp_path, _lz4_fatbin(block + bytes(64), block_size=0, declared=0, flags=0x11)) == []


# ---------------------------------------------------------------------------
# 5. Per-kernel launch metadata from .nv.info
# ---------------------------------------------------------------------------


class TestKernelLaunchMetadata:
    """``.nv.info`` entries are (format byte, attribute byte, ...); only SVAL
    entries carry a size.  The parser used to read every entry as a 16-bit id
    and a 16-bit size, so "REGCOUNT" matched KPARAM_INFO, inline HVAL values
    were skipped over as sizes, and the per-function attributes in the
    file-wide ``.nv.info`` (register count, frame and stack sizes, keyed by
    symbol index) were never read.  The one field it reported,
    ``param_cbank_size``, came back 792,324 for a kernel with 8 bytes of
    parameters.
    """

    # launch_meta.cu:
    #   __global__ void __launch_bounds__(256) bounded(float *o, const float *i, int n) {
    #     __shared__ float tile[512];
    #     int t = threadIdx.x; tile[t] = i[t]; __syncthreads(); o[t] = tile[(t * 7) & 511];
    #   }
    #   __device__ __noinline__ float deep(volatile float *p, int k) {
    #     float a[40]; for (int j = 0; j < 40; ++j) a[j] = p[j * k]; return a[k % 40];
    #   }
    #   __global__ void stacky(float *o, volatile float *p, int k) { o[threadIdx.x] = deep(p, k); }
    #   __global__ void plain(float *o) { o[threadIdx.x] = 1.f; }
    # $ nvcc -cubin -arch=sm_80 -o launch_meta_sm80.cubin launch_meta.cu   (nvcc 13.5)
    # $ cuobjdump -elf launch_meta_sm80.cubin   (cuobjdump 12.4 names the attributes)
    # $ cuobjdump -res-usage launch_meta_sm80.cubin
    GROUND_TRUTH = {
        "_Z5plainPf": {
            "register_count": 8,
            "frame_size": 0,
            "min_stack_size": 0,
            "param_cbank_size": 8,
            "max_register_count": 255,
        },
        "_Z6stackyPfPVfi": {
            "register_count": 40,
            "frame_size": 160,
            "min_stack_size": 160,
            "param_cbank_size": 20,
            "max_register_count": 255,
        },
        "_Z7boundedPfPKfi": {
            "register_count": 12,
            "frame_size": 0,
            "min_stack_size": 0,
            "param_cbank_size": 20,
            "max_register_count": 255,
            "max_threads_dims": [256, 1, 1],
            "max_threads_per_block": 256,
            "num_barriers": 1,
            "shared_memory_size": 2048,
        },
    }

    def test_every_kernel_matches_cuobjdump(self) -> None:
        blob = next(iter(CubinIngestPlugin().extract(_require("launch_meta_sm80.cubin"))))
        assert blob.container_metadata["nv_info"] == self.GROUND_TRUTH

    def test_an_inlined_device_function_is_not_a_kernel(self) -> None:
        """``deep`` has its own frame-size entry but is inlined into ``stacky``'s
        .text; it must not appear as a kernel of its own."""
        blob = next(iter(CubinIngestPlugin().extract(_require("launch_meta_sm80.cubin"))))
        assert not any("deep" in name for name in blob.container_metadata["nv_info"])
