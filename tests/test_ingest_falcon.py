# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the Falcon firmware ingest plugin.

Detection is by extension (``.fuc``) OR canonical NVIDIA-firmware
filename pattern (``gsp_*.bin``, ``sec2_*.bin``, ``pmu_*.bin``,
``acr_*.bin``, ``nvdec_*.bin``, ``nvenc_*.bin``, ``msvld_*.bin``,
etc.). Random ``.bin`` files don't auto-trigger Falcon ingest — too
high a false-positive rate.
"""

from __future__ import annotations

from pathlib import Path

from gpu_extract.plugins.falcon import FalconIngestPlugin


def _make_blob(path: Path, *, size: int = 4096) -> Path:
    path.write_bytes(b"\x00" * size)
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


def test_falcon_entry_point_declared_in_pyproject() -> None:
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    cfg = tomllib.loads(pyproject.read_text())
    ingest_entries = cfg["project"]["entry-points"]["gpu_extract.plugins"]
    assert "falcon" in ingest_entries
    assert ingest_entries["falcon"].endswith("FalconIngestPlugin")
