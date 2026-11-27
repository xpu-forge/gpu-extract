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
import struct
from pathlib import Path
from typing import NamedTuple

import pytest

from gpu_extract import ExtractorPlugin, _elf, iter_plugins
from gpu_extract.plugins.amd_offload import SHT_NOTE, SHT_PROGBITS, AmdOffloadIngestPlugin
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
    # Plugins other than ``expected_plugin`` that legitimately claim this
    # file. Empty for every self-describing container: only a *host* binary
    # can honestly be claimed twice, because more than one extractor knows how
    # to open the section it carries.
    also_detected_by: tuple[str, ...] = ()
    #: The exact ``target_arch`` values ``extract()`` must produce, as a sorted
    #: list. ``arch_pattern`` says what shape an architecture may have;
    #: this says which one this file actually holds, and is the assertion that
    #: notices a decoder reading the right field of the wrong offset.
    expected_archs: tuple[str, ...] = ()


# ``a``/``f`` are arch-*variant* targets (sm_90a, sm_100f), not decoder noise:
# nvcc emits them and cuobjdump names them, so the shape has to admit them.
_SM = re.compile(r"^sm_\d+[af]?$")
_SPIRV = re.compile(r"^spirv$")
_GFX = re.compile(r"^gfx\d+[a-z]?$")
_UNKNOWN_ARCH = re.compile(r"^unknown$")
_INTEL = re.compile(r"^(Gen\d+|XeHP|XeHPG|XeHPC|XeLPG|Xe2|Xe3|unknown)$")


MATRIX: list[IngestCase] = [
    # NVIDIA -- cubins
    IngestCase("cubins/saxpy_sm80.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_80",)),
    IngestCase("cubins/matmul_sm80.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_80",)),
    IngestCase("cubins/shared_reduce_sm80.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_80",)),
    IngestCase("cubins/warp_reduce_sm89.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_89",)),
    IngestCase("cubins/atomic_histogram_sm90.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_90",)),
    IngestCase("cubins/dotprod_sm75.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_75",)),
    # CUDA 13 output. Every fixture above it is the older e_flags layout, where
    # the low byte *is* the SM version -- which is why "read the low byte"
    # survived here for so long. nvcc 13 marks pre-Blackwell targets with a low
    # byte of 0x04 and moves the version to bits[15:8], so these six rows above
    # decoded correctly while every CUDA 13 cubin came back as ``sm_4``.
    IngestCase("cubins/saxpy_cuda13_sm80.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_80",)),
    IngestCase("cubins/saxpy_cuda13_sm100.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_100",)),
    # sm_90 and sm_90a are byte-identical in e_flags under CUDA 13; the suffix
    # comes from the .note.nv.tkinfo note, as it does for cuobjdump.
    IngestCase("cubins/saxpy_cuda13_sm90a.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_90a",)),
    # nvcc 13.5, three kernels with launch bounds, shared memory and a stack
    # frame; its .nv.info metadata is pinned in test_nvidia_real_toolkit_output.
    IngestCase("cubins/launch_meta_sm80.cubin", "cubin", "nvidia", "cubin", _SM, expected_archs=("sm_80",)),
    # A CUDA 13 .nv_fatbin section: three containers, eight of the nine ELF
    # entries zstd-compressed, two of them arch-variant targets. The walk used
    # to read the container at offset 0 and stop, and the entry parser rejected
    # a zstd frame for not starting with an ELF magic -- so on real toolkit output
    # this shape lost nearly all of its entries. Counts match ``cuobjdump -lelf``.
    IngestCase(
        "cubins/multiarch_cuda13.fatbin",
        "fatbin",
        "nvidia",
        "fatbin_extracted",
        _SM,
        min_blobs=9,
        expected_archs=("sm_120", "sm_120", "sm_75", "sm_75", "sm_75", "sm_80", "sm_80", "sm_90a", "sm_90a"),
    ),
    # A CUDA 12.4 .nv_fatbin section: three containers, eight of the nine ELF
    # entries LZ4-compressed. The LZ4 token before the ELF magic used to be
    # skipped as a "framing byte" and the compressed stream emitted as a
    # cubin. Archs match ``cuobjdump -lelf``; bytes are pinned in
    # test_nvidia_real_toolkit_output.py.
    IngestCase(
        "cubins/multiarch_cuda12.fatbin",
        "fatbin",
        "nvidia",
        "fatbin_extracted",
        _SM,
        min_blobs=9,
        expected_archs=("sm_52", "sm_60", "sm_60", "sm_75", "sm_75", "sm_80", "sm_80", "sm_90a", "sm_90a"),
    ),
    # A static archive: two relocatable objects, each with its own compressed
    # multi-arch .nv_fatbin. Only shared objects used to be opened -- a static
    # archive came back empty, with nothing saying the format was simply
    # unsupported. Counts match ``cuobjdump -lelf``.
    IngestCase(
        "cubins/multiarch_cuda13.a",
        "ar_archive",
        "nvidia",
        "fatbin_extracted",
        _SM,
        min_blobs=6,
        expected_archs=("sm_75", "sm_75", "sm_80", "sm_80", "sm_90a", "sm_90a"),
    ),
    # NVIDIA -- fatbin. Both fixtures are CUDA 12.x output, whose entry header
    # is 64 bytes with sm_version at +28; the +20 slot a CUDA 11.x header uses
    # holds the high half of compressed_size and reads as zero. Reading +20
    # unconditionally labelled every CUDA 12.x cubin "unknown", so the arch
    # here is pinned exactly rather than by a pattern that accepts "unknown".
    IngestCase(
        "cubins/saxpy.fatbin",
        "fatbin",
        "nvidia",
        "fatbin_extracted",
        _SM,
        expected_archs=("sm_80",),
    ),
    IngestCase(
        "cubins/saxpy_multi.fatbin",
        "fatbin",
        "nvidia",
        "fatbin_extracted",
        _SM,
        min_blobs=3,
        expected_archs=("sm_80", "sm_86", "sm_90"),
    ),
    # AMD -- code objects
    IngestCase("code_objects/saxpy_gfx940.co", "amd_offload", "amd", "amdgpu_co", _GFX, expected_archs=("gfx940",)),
    IngestCase("code_objects/saxpy_gfx1100.co", "amd_offload", "amd", "amdgpu_co", _GFX, expected_archs=("gfx1100",)),
    # Clang offload bundles -- handled by amd_clang_bundle, not amd_offload.
    IngestCase(
        "code_objects/fp64_math_gfx1100.co",
        "amd_clang_bundle",
        "amd",
        "amdgpu_co",
        _GFX,
        expected_archs=("gfx1100",),
    ),
    IngestCase(
        "code_objects/warp_reduce_gfx1100.co",
        "amd_clang_bundle",
        "amd",
        "amdgpu_co",
        _GFX,
        expected_archs=("gfx1100",),
    ),
    # NVIDIA -- PTX text (record-only: the blob is the .ptx source).
    IngestCase("ptx/saxpy_sm80.ptx", "ptx", "nvidia", "ptx_text", _SM, expected_archs=("sm_80",)),
    # SPIR-V (Intel oneAPI / SYCL IR, record-only).  Tagged vendor="intel"
    # by convention -- SPIR-V itself is vendor-neutral, but Intel's
    # oneAPI/SYCL is the dominant producer of it.
    IngestCase("spirv/minimal_compute.spv", "spirv", "intel", "spirv", _SPIRV, expected_archs=("spirv",)),
    # Windows PE host binary with an embedded fatbin section. The emitted blob
    # is a fatbin_extracted from the inner NVIDIA payload -- the same CUDA 12.x
    # fatbin as cubins/saxpy.fatbin, so it must decode to the same sm_80.
    IngestCase(
        "pe/minimal_with_fatbin.dll",
        "pe_host",
        "nvidia",
        "fatbin_extracted",
        _SM,
        expected_archs=("sm_80",),
    ),
    # macOS Mach-O host with embedded fatbin.
    IngestCase(
        "macho/minimal_with_fatbin.dylib",
        "macho_host",
        "nvidia",
        "fatbin_extracted",
        _SM,
        expected_archs=("sm_80",),
    ),
    # A real ROCm host executable: an x86-64 ELF whose .hip_fatbin holds a
    # clang offload bundle with two AMD code objects. host_elf is the only
    # non-experimental plugin that had no committed fixture at all, and the
    # README devotes a paragraph to it.
    #
    # amd_offload claims it too, and correctly: it is a host ELF with a HIP
    # fatbin section, which is the second of the two shapes that plugin
    # handles. Two extractors claiming one host binary is the documented
    # behaviour ("a PE or Mach-O host image can carry .nv_fatbin and
    # .hip_fatbin side by side, and both come out"), not an ambiguity.
    IngestCase(
        "host_elf/hip_fat_binary",
        "host_elf",
        "amd",
        "amdgpu_co",
        _GFX,
        min_blobs=2,
        also_detected_by=("amd_offload",),
        expected_archs=("gfx1100", "gfx900"),
    ),
    # Intel -- ZE binaries
    # A hand-built minimal zebin: no .note.intelgt.compat, no .ze_info, so the
    # architecture genuinely cannot be recovered. It is here to prove a zebin
    # with no metadata still ingests, not to assert an architecture.
    IngestCase(
        "ze_binaries/saxpy_minimal_synthetic.bin",
        "ze_binary",
        "intel",
        "ze_binary",
        _UNKNOWN_ARCH,
        expected_archs=("unknown",),
    ),
    IngestCase("ze_binaries/saxpy_tgllp.bin", "ze_binary", "intel", "ze_binary", _INTEL, expected_archs=("Gen12",)),
    IngestCase("ze_binaries/gemm_naive_mtl.bin", "ze_binary", "intel", "ze_binary", _INTEL, expected_archs=("XeLPG",)),
    IngestCase(
        "ze_binaries/relu_forward_dg2.bin", "ze_binary", "intel", "ze_binary", _INTEL, expected_archs=("XeHPG",)
    ),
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
    """For each fixture, exactly the listed plugins should detect it."""
    path = FIXTURES_DIR / case.fixture
    assert path.exists(), f"fixture missing: {path}"

    head = _load_head(path)
    matched = sorted(p.name for p in _all_plugins() if p.detect(path, head))
    expected = sorted({case.expected_plugin, *case.also_detected_by})
    assert matched == expected, f"{case.fixture}: expected {expected!r} to detect, got {matched!r}"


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

    if case.expected_archs:
        assert sorted(b.target_arch for b in blobs) == sorted(case.expected_archs), (
            f"{case.fixture}: target_arch set changed -- "
            f"got {sorted(b.target_arch for b in blobs)!r}, expected {sorted(case.expected_archs)!r}"
        )


def test_every_extracting_row_pins_its_architectures() -> None:
    """A row that yields blobs must say which architectures it yields.

    ``arch_pattern`` alone accepts a whole family of answers. It used to accept
    ``"unknown"`` for four rows, which is precisely what the CUDA 12.x
    sm-offset bug produced -- so the fix for that bug was fully revertible with
    the suite green. A row that emits blobs and pins no architecture can hide
    the same class of defect again.
    """

    unpinned = [case.fixture for case in MATRIX if case.min_blobs > 0 and not case.expected_archs]
    assert not unpinned, "matrix rows emit blobs but pin no target_arch: " + ", ".join(unpinned)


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


def _with_e_flags_mach(raw: bytes, mach: int) -> bytes:
    """Return *raw* with the low byte of ``e_flags`` replaced by *mach*."""

    out = bytearray(raw)
    out[48] = mach
    return bytes(out)


def _without_hsa_note(raw: bytes) -> bytes:
    """Return *raw* with its AMDGPU metadata note made unfindable.

    The note is located by ``sh_type == SHT_NOTE``; retyping the section to
    PROGBITS leaves every byte and every offset where it was and removes only
    the plugin's route to it. Nothing else in the object moves, so the only
    difference between this and the input is that the authoritative target is
    gone.
    """

    hdr = _elf.parse_elf_header(raw)
    sections = _elf.parse_section_headers(raw, hdr)
    out = bytearray(raw)
    retyped = 0
    for index, sec in enumerate(sections):
        if sec["sh_type"] != SHT_NOTE:
            continue
        note = raw[sec["sh_offset"] : sec["sh_offset"] + sec["sh_size"]]
        if b"AMDGPU" not in note:
            continue
        sh_type_off = hdr["e_shoff"] + index * hdr["e_shentsize"] + 4
        struct.pack_into("<I", out, sh_type_off, SHT_PROGBITS)
        retyped += 1
    assert retyped, "fixture carries no AMDGPU note to remove"
    return bytes(out)


def test_hsa_target_overrides_a_disagreeing_e_flags(tmp_path: Path) -> None:
    """The HSA note wins when the two sources disagree.

    This is the only test of that rule, and the version it replaces could not
    fail. It read ``saxpy_gfx940.co`` unmodified and asserted ``gfx940`` -- but
    since the mach table was corrected, ``e_flags`` on that file *also* says
    gfx940, so the assertion held with the override in place, with the override
    deleted, and with the HSA note stripped out entirely.

    Manufacturing the disagreement is what makes it a test: the same object,
    with ``e_flags`` rewritten to mach 0x3f (gfx90a), must still come back
    gfx940, because that is what its note says.
    """

    raw = (FIXTURES_DIR / "code_objects/saxpy_gfx940.co").read_bytes()
    assert raw[48] == 0x40, "fixture's e_flags mach changed; the premise below no longer holds"

    disagreeing = tmp_path / "e_flags_says_gfx90a.co"
    disagreeing.write_bytes(_with_e_flags_mach(raw, 0x3F))

    blobs = list(AmdOffloadIngestPlugin().extract(disagreeing))
    assert len(blobs) == 1
    assert blobs[0].container_metadata["e_flags"] & 0xFF == 0x3F, "the rewrite did not take"
    assert blobs[0].target_arch == "gfx940", "e_flags was preferred over the authoritative HSA note"


def test_e_flags_is_used_when_there_is_no_hsa_note(tmp_path: Path) -> None:
    """The other half of the rule, and the half that proves the first.

    Without this, deleting the HSA note handling entirely would leave
    ``test_hsa_target_overrides_a_disagreeing_e_flags`` looking like a test of
    the mach table. Here the note is gone and ``e_flags`` says gfx90a, so
    gfx90a is the answer -- which also means the previous test's gfx940 can
    only have come from the note.
    """

    raw = (FIXTURES_DIR / "code_objects/saxpy_gfx940.co").read_bytes()
    stripped = tmp_path / "no_note.co"
    stripped.write_bytes(_without_hsa_note(_with_e_flags_mach(raw, 0x3F)))

    blobs = list(AmdOffloadIngestPlugin().extract(stripped))
    assert len(blobs) == 1
    assert "hsa" not in blobs[0].container_metadata, "the note was still found"
    assert blobs[0].target_arch == "gfx90a"


def test_stripping_the_hsa_note_is_visible_at_all() -> None:
    """The note-removal helper must actually remove something.

    ``_without_hsa_note`` silently doing nothing would make the test above
    pass for the wrong reason, so the untouched fixture is asserted to carry
    the metadata the helper removes.
    """

    blobs = list(AmdOffloadIngestPlugin().extract(FIXTURES_DIR / "code_objects/saxpy_gfx940.co"))
    assert isinstance(blobs[0].container_metadata.get("hsa"), dict)


#: The plugins the README marks experimental. Each is kept deliberately and
#: none has a committed fixture -- the formats are undocumented and the sample
#: images are not ours to publish. The Apple Metal path is experimental too, but
#: it lives inside ``macho_host``, which the NVIDIA Mach-O fixture covers, so it
#: has no entry here.
_EXPERIMENTAL = frozenset({"falcon", "gsp_riscv", "nvgi_vbios", "onnx", "tensorrt", "tflite"})


def test_every_non_experimental_plugin_has_a_committed_fixture() -> None:
    """The README's claim, made checkable.

    "Everything not marked experimental is exercised by a committed fixture on
    every test run" was false when it was written: ``host_elf`` had none,
    despite the README devoting a paragraph to it. A sentence in a README
    cannot notice when it stops being true, so this asserts it.

    Detection rather than extraction is the bar, because two plugins here
    legitimately recognise a container that a third unpacks.
    """

    claimed: set[str] = set()
    for path in FIXTURES_DIR.rglob("*"):
        if not path.is_file() or path.suffix == ".py":
            continue
        head = _load_head(path)
        for plugin in _all_plugins():
            if plugin.detect(path, head):
                claimed.add(plugin.name)

    uncovered = sorted({p.name for p in _all_plugins()} - _EXPERIMENTAL - claimed)
    assert not uncovered, (
        "non-experimental plugins with no committed fixture: "
        + ", ".join(uncovered)
        + " -- either commit one or mark them experimental in the README"
    )


def test_the_experimental_list_names_plugins_that_exist() -> None:
    """A typo in ``_EXPERIMENTAL`` would silently excuse nothing, or excuse a
    plugin that no longer exists while a real gap goes unreported."""

    registered = {p.name for p in _all_plugins()}
    assert _EXPERIMENTAL <= registered, f"unknown plugin names: {sorted(_EXPERIMENTAL - registered)}"


def test_matrix_covers_every_binary_fixture() -> None:
    """Every binary GPU fixture on disk must appear in the matrix.

    Catches the failure mode where a fixture is added without a
    matching matrix row (meaning we quietly stopped testing it).
    """
    tracked = {case.fixture for case in MATRIX}
    # Every file, not a list of extensions. The list missed anything named
    # without one -- which is how a real ROCm host executable could sit in
    # fixtures/ uncovered while this test stayed green. The only exclusions
    # are the .py scripts that *build* fixtures.
    on_disk = {
        str(path.relative_to(FIXTURES_DIR))
        for path in FIXTURES_DIR.rglob("*")
        if path.is_file() and path.suffix != ".py"
    }

    missing = on_disk - tracked
    assert not missing, f"fixtures not covered by the ingest matrix: {sorted(missing)}"
