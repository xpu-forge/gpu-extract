# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the Falcon firmware ingest plugin.

Detection needs a canonical NVIDIA-firmware name -- the ``.fuc`` extension, or
``gsp_*.bin`` / ``sec2_*.bin`` / ``pmu_*.bin`` / ``acr_*.bin`` / ``nvdec_*.bin``
and friends -- *and* bytes that could plausibly be compiled microcontroller
code. Raw Falcon firmware carries no magic of its own, so the name is the only
positive signal there is; on its own it is far too weak, and requiring the
content to be plausible as well is what keeps the plugin from inventing
firmware out of whatever it was pointed at.

Every input here used to be 4096 zero bytes, which meant these tests asserted
that a run of zeros is NVIDIA Falcon firmware. They passed because ``detect()``
was a filename regex with no content check at all: the same plugin claimed a
PNG, a CSV, a JSON config and a Markdown file, and reported each through the
public API as ``vendor=nvidia arch=fuc5 fmt=falcon_fuc_raw``.

The builder below now emits deterministic pseudo-random bytes -- not code, but
byte-statistically like it, and specifically not a constant and not text. The
things the old builder could not express are the declined cases at the bottom
of this file.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from gpu_extract.plugins.falcon import FalconIngestPlugin


def _make_blob(path: Path, *, size: int = 4096, seed: int = 0) -> Path:
    """Write *size* bytes that could plausibly be compiled code.

    Seeded, so a failure is reproducible and the corpus does not change from
    run to run. ``random`` is used for shape, not for anything security-
    relevant: these are test inputs, and the only properties that matter are
    that the bytes are neither a single repeated value nor text.
    """
    # ``random`` rather than ``secrets``: these are test inputs whose only
    # required property is reproducibility, and a seeded PRNG is the point.
    path.write_bytes(random.Random(seed).randbytes(size))
    return path


# ---------------------------------------------------------------------------
# Detection by extension
# ---------------------------------------------------------------------------


def test_falcon_detects_fuc_extension(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "fw.fuc")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_falcon_detects_fuc5_extension(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "fw.fuc5")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


# ---------------------------------------------------------------------------
# Detection by filename pattern
# ---------------------------------------------------------------------------


def test_falcon_detects_gsp_firmware(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "gsp_ga102.bin")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_falcon_detects_sec2_firmware(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "sec2_ga102_load.bin")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_falcon_detects_pmu_firmware(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "pmu_ga102.bin")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_falcon_detects_acr_firmware(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "acr_unload_ga102.bin")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_falcon_detects_nvdec_firmware(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "nvdec_ga102.bin")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_falcon_rejects_generic_bin(tmp_path: Path) -> None:
    """A random ``.bin`` file without a NVIDIA-firmware-canonical
    prefix must NOT be detected as Falcon."""
    p = _make_blob(tmp_path / "random_data.bin")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is False


def test_falcon_rejects_cubin(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "kernel.cubin")
    plugin = FalconIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is False


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_falcon_extract_yields_one_blob(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "gsp_ga102.bin", size=8192)
    blobs = list(FalconIngestPlugin().extract(p))
    assert len(blobs) == 1
    blob = blobs[0]
    # vendor names the silicon, not the engine. Falcon is an NVIDIA
    # microcontroller, so a consumer filtering on vendor == "nvidia" has to
    # see it; the engine is carried in container_format / target_arch.
    assert blob.vendor == "nvidia"
    assert blob.container_format == "falcon_fuc_raw"


def test_falcon_extract_blob_carries_size_metadata(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "gsp_ga102.bin", size=8192)
    blob = next(iter(FalconIngestPlugin().extract(p)))
    assert blob.container_metadata.get("blob_size_bytes") == 8192


def test_falcon_extract_guesses_fuc5_for_gsp(tmp_path: Path) -> None:
    """GSP only ships on Turing+ → fuc5 by inference."""
    p = _make_blob(tmp_path / "gsp_ga102.bin")
    blob = next(iter(FalconIngestPlugin().extract(p)))
    assert blob.target_arch == "fuc5"


def test_falcon_extract_respects_fuc4_filename_hint(tmp_path: Path) -> None:
    p = _make_blob(tmp_path / "pmu_fuc4_gp100.bin")
    blob = next(iter(FalconIngestPlugin().extract(p)))
    assert blob.target_arch == "fuc4"


def test_falcon_extract_handles_too_small(tmp_path: Path) -> None:
    """Below the minimum size cap, extract yields zero blobs."""
    p = _make_blob(tmp_path / "tiny_gsp.bin", size=64)
    blobs = list(FalconIngestPlugin().extract(p))
    assert blobs == []


def test_falcon_extract_default_target_arch_is_fuc5(tmp_path: Path) -> None:
    """A file matching .fuc extension but with no fuc4 / fuc5 / gsp
    hint defaults to fuc5 (modern)."""
    p = _make_blob(tmp_path / "mystery.fuc")
    blob = next(iter(FalconIngestPlugin().extract(p)))
    assert blob.target_arch == "fuc5"


# ---------------------------------------------------------------------------
# Content that is not firmware, under a name that is
# ---------------------------------------------------------------------------
#
# None of these can be written against a builder that emits a constant: the
# input has to be a *specific* wrong thing. Each was reported as fuc5 firmware
# before the content check existed.


def _png(size: int = 4096) -> bytes:
    """A PNG header followed by plausible-looking compressed data.

    The body is deliberately high-entropy so that only the magic distinguishes
    it -- an entropy heuristic alone would let this through.
    """
    return b"\x89PNG\r\n\x1a\n" + random.Random(1).randbytes(size - 8)


_NOT_FIRMWARE = {
    "a PNG": _png(),
    "a gzip stream": b"\x1f\x8b\x08" + random.Random(2).randbytes(4093),
    "a ZIP archive": b"PK\x03\x04" + random.Random(3).randbytes(4092),
    "a JSON config": b'{"chip": "ga102", "revision": 1, "entries": [1, 2, 3]}\n' * 80,
    "a CSV table": b"offset,size,flags\n0,4096,1\n4096,8192,3\n" * 120,
    "a Markdown file": b"# GSP firmware notes\n\nSee the release notes for GA102.\n" * 80,
    "a run of zeros": b"\x00" * 4096,
    "erased flash": b"\xff" * 4096,
    "a repeating pattern": b"\xde\xad\xbe\xef" * 1024,
}


@pytest.mark.parametrize("what", sorted(_NOT_FIRMWARE))
@pytest.mark.parametrize("name", ["pmu_ga102.bin", "gsp_ga102.bin", "acr_unload_ga102.bin", "mystery.fuc"])
def test_falcon_declines_non_firmware_under_a_firmware_name(tmp_path: Path, what: str, name: str) -> None:
    """A canonical NVIDIA firmware name over content that is demonstrably
    something else must be declined.

    The filename patterns are a hint. Treating them as proof is what made this
    plugin fabricate firmware from ordinary files.
    """
    path = tmp_path / name
    path.write_bytes(_NOT_FIRMWARE[what])
    plugin = FalconIngestPlugin()
    assert plugin.detect(path, path.read_bytes()[:1024]) is False, f"{what} was claimed as Falcon firmware"


@pytest.mark.parametrize("what", sorted(_NOT_FIRMWARE))
def test_nothing_reaches_the_public_api_from_a_non_firmware_file(tmp_path: Path, what: str) -> None:
    """The end-to-end statement of the same thing.

    ``detect()`` returning False is only half of it -- what a reviewer proved
    was that ``extract_blobs()`` handed back a blob claiming to be NVIDIA
    Falcon code. This asserts on the public surface, so a future detection
    bypass shows up here too.
    """
    import gpu_extract

    path = tmp_path / "pmu_ga102.bin"
    path.write_bytes(_NOT_FIRMWARE[what])
    blobs = [b for b in gpu_extract.extract_blobs(path) if b.container_format.startswith("falcon")]
    assert blobs == [], f"{what} was extracted as {blobs[0].container_format if blobs else ''}"


def test_falcon_entry_point_declared_in_pyproject() -> None:
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    cfg = tomllib.loads(pyproject.read_text())
    ingest_entries = cfg["project"]["entry-points"]["gpu_extract.plugins"]
    assert "falcon" in ingest_entries
    assert ingest_entries["falcon"].endswith("FalconIngestPlugin")
