# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest matrix test: every fixture file under ``fixtures/`` has a
row in the matrix that documents which plugin should handle it and
what the emitted :class:`GPUCodeBlob` should look like.

Adding a new supported format takes two steps: commit the fixture, add
a row here. Removing format support without updating this file breaks
the build.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

import pytest

from gpu_extract import ExtractorPlugin, iter_plugins
from gpu_extract.plugins.amd_offload import AmdOffloadIngestPlugin
from gpu_extract.types import GPUCodeBlob

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class IngestCase(NamedTuple):
    """One row of the ingest matrix."""

    fixture: str  # path relative to tests/fixtures/
    expected_plugin: str  # name of the plugin whose detect() should fire
    expected_vendor: str  # nvidia / amd / intel
    expected_container: str  # container_format string on the emitted blob
    arch_pattern: re.Pattern[str]  # regex the blob's target_arch must match
    min_blobs: int = 1  # lower bound on extracted blob count
    xfail_reason: str = ""  # non-empty -> xfail with this reason


_SM = re.compile(r"^sm_\d+$")
_SPIRV = re.compile(r"^spirv$")
# Fatbin entries sometimes carry sm_version=0 in the entry header; the
# plugin reports "unknown" for those.  Reading the SM back off the
# embedded cubin's ELF e_flags would fix it, and is not implemented --
# until it is, this pattern cannot tighten to _SM.
_SM_OR_UNKNOWN = re.compile(r"^(sm_\d+|unknown)$")
_GFX = re.compile(r"^gfx\d+[a-z]?$")
_UNKNOWN_ARCH = re.compile(r"^unknown$")
_INTEL = re.compile(r"^(Gen\d+|XeHP|XeHPG|XeHPC|XeLPG|Xe2|Xe3|unknown)$")


MATRIX: list[IngestCase] = [
    # NVIDIA -- cubins
    IngestCase("cubins/saxpy_sm80.cubin", "cubin", "nvidia", "cubin", _SM),
    IngestCase("cubins/matmul_sm80.cubin", "cubin", "nvidia", "cubin", _SM),
    IngestCase("cubins/shared_reduce_sm80.cubin", "cubin", "nvidia", "cubin", _SM),
    IngestCase("cubins/warp_reduce_sm89.cubin", "cubin", "nvidia", "cubin", _SM),
    IngestCase("cubins/atomic_histogram_sm90.cubin", "cubin", "nvidia", "cubin", _SM),
    IngestCase("cubins/dotprod_sm75.cubin", "cubin", "nvidia", "cubin", _SM),
    # NVIDIA -- fatbin
    IngestCase("cubins/saxpy.fatbin", "fatbin", "nvidia", "fatbin_extracted", _SM_OR_UNKNOWN),
    # AMD -- code objects
    IngestCase("code_objects/saxpy_gfx940.co", "amd_offload", "amd", "amdgpu_co", _GFX),
    IngestCase("code_objects/saxpy_gfx1100.co", "amd_offload", "amd", "amdgpu_co", _GFX),
    # Clang offload bundles -- handled by amd_clang_bundle, not amd_offload.
    IngestCase(
        "code_objects/fp64_math_gfx1100.co",
        "amd_clang_bundle",
        "amd",
        "amdgpu_co",
        _GFX,
    ),
    IngestCase(
        "code_objects/warp_reduce_gfx1100.co",
        "amd_clang_bundle",
        "amd",
        "amdgpu_co",
        _GFX,
    ),
    # NVIDIA -- PTX text (record-only: the blob is the .ptx source).
    IngestCase("ptx/saxpy_sm80.ptx", "ptx", "nvidia", "ptx_text", _SM),
    # SPIR-V (Intel oneAPI / SYCL IR, record-only).  Tagged vendor="intel"
    # by convention -- SPIR-V itself is vendor-neutral, but Intel's
    # oneAPI/SYCL is the dominant producer of it.
    IngestCase("spirv/minimal_compute.spv", "spirv", "intel", "spirv", _SPIRV),
    # Windows PE host binary with an embedded fatbin section.
    # The emitted blob is a fatbin_extracted from the inner NVIDIA payload;
    # target_arch "unknown" matches the saxpy.fatbin fixture above for the
    # same reason (sm_version=0 in the entry header).
    IngestCase(
        "pe/minimal_with_fatbin.dll",
        "pe_host",
        "nvidia",
        "fatbin_extracted",
        _SM_OR_UNKNOWN,
    ),
    # macOS Mach-O host with embedded fatbin.
    IngestCase(
        "macho/minimal_with_fatbin.dylib",
        "macho_host",
        "nvidia",
        "fatbin_extracted",
        _SM_OR_UNKNOWN,
    ),
    # Intel -- ZE binaries
    # A hand-built minimal zebin: no .note.intelgt.compat, no .ze_info, so the
    # architecture genuinely cannot be recovered. It is here to prove a zebin
    # with no metadata still ingests, not to assert an architecture.
    IngestCase("ze_binaries/saxpy_minimal_synthetic.bin", "ze_binary", "intel", "ze_binary", _UNKNOWN_ARCH),
    IngestCase("ze_binaries/saxpy_tgllp.bin", "ze_binary", "intel", "ze_binary", _INTEL),
    IngestCase("ze_binaries/gemm_naive_mtl.bin", "ze_binary", "intel", "ze_binary", _INTEL),
    IngestCase("ze_binaries/relu_forward_dg2.bin", "ze_binary", "intel", "ze_binary", _INTEL),
    # ML framework containers — detection-only, yield zero blobs.
    # The per-blob iteration in `test_extract_matches_matrix` is a no-op
    # when `min_blobs=0` and `blobs=[]`. The vendor / container / arch
    # fields are sentinels that match nothing because no blob is yielded.
    IngestCase("safetensors/tiny_model.safetensors", "safetensors", "", "", _SM, min_blobs=0),
    IngestCase("pytorch/tiny_clean.pt", "pytorch", "", "", _SM, min_blobs=0),
    IngestCase("pytorch/tiny_suspicious.pt", "pytorch", "", "", _SM, min_blobs=0),
]


# All registered ingest plugins, instantiated once.  The matrix expectation
# "exactly one plugin.detect() should return True" relies on this list
# being the complete set.
def _all_plugins() -> list[ExtractorPlugin]:
    """Every registered extractor, discovered rather than listed.

    This used to be a hand-written list. It had drifted to 12 of the 18
    registered plugins, and the six it omitted were exactly the ones with no
    fixtures -- so the "exactly one plugin claims each file" guarantee below
    was never actually checked against them. Deriving the list from the entry
    points means it cannot drift again.
    """

    return iter_plugins()


def _load_head(path: Path) -> bytes:
    return path.read_bytes()[:1024]


def _params() -> list:
    out = []
    for case in MATRIX:
        marks = [pytest.mark.xfail(reason=case.xfail_reason, strict=True)] if case.xfail_reason else []
        out.append(pytest.param(case, id=case.fixture, marks=marks))
    return out


@pytest.mark.parametrize("case", _params())
def test_detection_is_unambiguous(case: IngestCase) -> None:
    """For each fixture, exactly the expected plugin should detect it."""
    path = FIXTURES_DIR / case.fixture
    assert path.exists(), f"fixture missing: {path}"

    head = _load_head(path)
    matched = [p.name for p in _all_plugins() if p.detect(path, head)]
    assert matched == [
        case.expected_plugin
    ], f"{case.fixture}: expected only {case.expected_plugin!r} to detect, got {matched!r}"


@pytest.mark.parametrize("case", _params())
def test_extract_matches_matrix(case: IngestCase) -> None:
    """Run extract() and assert the emitted blobs match the matrix row."""
    path = FIXTURES_DIR / case.fixture
    plugin = next(p for p in _all_plugins() if p.name == case.expected_plugin)

    blobs = list(plugin.extract(path))

    assert len(blobs) >= case.min_blobs, f"{case.fixture}: expected >={case.min_blobs} blobs, got {len(blobs)}"
    for blob in blobs:
        assert isinstance(blob, GPUCodeBlob)
        assert blob.vendor == case.expected_vendor
        assert blob.container_format == case.expected_container
        assert case.arch_pattern.match(
            blob.target_arch
        ), f"{case.fixture}: target_arch {blob.target_arch!r} did not match {case.arch_pattern.pattern}"
        # blob_id must be the sha256 of the raw bytes -- enforced by
        # GPUCodeBlob.from_bytes() in core.types; re-assert here so a
        # future refactor that bypasses the classmethod is caught.
        import hashlib

        assert blob.blob_id == hashlib.sha256(blob.raw_bytes).hexdigest()


@pytest.mark.parametrize(
    "fixture,expected_target_prefix",
    [
        ("code_objects/saxpy_gfx940.co", "amdgcn-amd-amdhsa--gfx940"),
        ("code_objects/saxpy_gfx1100.co", "amdgcn-amd-amdhsa--gfx1100"),
    ],
    ids=lambda v: str(v),
)
def test_hsa_metadata_extracted(fixture: str, expected_target_prefix: str) -> None:
    """AMD code objects must surface their HSA metadata under container_metadata['hsa']."""
    path = FIXTURES_DIR / fixture
    plugin = AmdOffloadIngestPlugin()
    blobs = list(plugin.extract(path))
    assert len(blobs) == 1
    hsa = blobs[0].container_metadata.get("hsa")
    assert isinstance(hsa, dict), f"{fixture}: expected HSA metadata dict, got {type(hsa)}"
    assert hsa.get("amdhsa.target") == expected_target_prefix
    kernels = hsa.get("amdhsa.kernels", [])
    assert isinstance(kernels, list) and kernels, f"{fixture}: expected non-empty kernels list"


def test_hsa_target_overrides_incorrect_e_flags() -> None:
    """When the HSA target disagrees with e_flags mach, the blob's
    target_arch must follow HSA (authoritative) rather than e_flags.

    saxpy_gfx940.co's e_flags encodes mach=0x40 which maps to gfx1101 in
    the static table, but its HSA metadata target is gfx940.  The blob
    must reflect gfx940.
    """
    path = FIXTURES_DIR / "code_objects/saxpy_gfx940.co"
    plugin = AmdOffloadIngestPlugin()
    blobs = list(plugin.extract(path))
    assert len(blobs) == 1
    assert blobs[0].target_arch == "gfx940"


def test_matrix_covers_every_binary_fixture() -> None:
    """Every binary GPU fixture on disk must appear in the matrix.

    Catches the failure mode where a fixture is added without a
    matching matrix row (meaning we quietly stopped testing it).
    """
    tracked = {case.fixture for case in MATRIX}
    on_disk: set[str] = set()
    for ext in (
        ".cubin",
        ".fatbin",
        ".co",
        ".bin",
        ".elf",
        ".plan",
        ".trt",
        ".engine",
        ".ptx",
        ".spv",
        ".dll",
        ".exe",
        ".dylib",
        ".bundle",
        ".safetensors",
        ".pt",
        ".pth",
        ".ckpt",
    ):
        for path in FIXTURES_DIR.rglob(f"*{ext}"):
            on_disk.add(str(path.relative_to(FIXTURES_DIR)))

    missing = on_disk - tracked
    assert not missing, f"fixtures not covered by the ingest matrix: {sorted(missing)}"
