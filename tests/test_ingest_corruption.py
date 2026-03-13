# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Negative fixture matrix: feed every ingest plugin corrupted versions
of each real fixture and assert it fails cleanly.

"Fails cleanly" means one of:

1. ``detect()`` returns ``False`` -- the file no longer looks like
   something the plugin should touch, so the caller never calls
   ``extract()`` on it.
2. ``detect()`` returns ``True`` and ``extract()`` raises
   :class:`gpu_extract.exceptions.ExtractError` (or a subclass) --
   the plugin recognized the envelope but rejected a malformed body.
3. ``detect()`` returns ``True`` and ``extract()`` yields structurally
   valid :class:`GPUCodeBlob`s (some corruption categories happen to
   land on a parseable sub-fragment -- that's fine).

**Not acceptable**: an uncaught ``Exception`` (``struct.error``,
``IndexError``, ``UnicodeDecodeError``, etc.) escaping either method.
Those are silent-crash bugs and are what this test is designed to
catch as the ingest surface grows.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from gpu_extract import ExtractorPlugin, iter_plugins
from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"

# Every binary fixture that represents a currently-supported format.
# Matches the non-xfail rows of test_ingest_matrix.py.
_POSITIVE_FIXTURES = [
    "cubins/saxpy_sm80.cubin",
    "cubins/matmul_sm80.cubin",
    "cubins/shared_reduce_sm80.cubin",
    "cubins/warp_reduce_sm89.cubin",
    "cubins/atomic_histogram_sm90.cubin",
    "cubins/saxpy.fatbin",
    "code_objects/saxpy_gfx940.co",
    "code_objects/saxpy_gfx1100.co",
    "code_objects/fp64_math_gfx1100.co",
    "code_objects/warp_reduce_gfx1100.co",
    "ze_binaries/saxpy_minimal_synthetic.bin",
    "ze_binaries/saxpy_tgllp.bin",
    "ze_binaries/gemm_naive_mtl.bin",
    "ze_binaries/relu_forward_dg2.bin",
    "ptx/saxpy_sm80.ptx",
    "spirv/minimal_compute.spv",
    "pe/minimal_with_fatbin.dll",
    "macho/minimal_with_fatbin.dylib",
]


def _all_plugins() -> list[ExtractorPlugin]:
    """Every registered extractor, discovered rather than listed.

    This used to be a hand-written list. It had drifted to 12 of the 18
    registered plugins, and the six it omitted were exactly the ones with no
    fixtures -- so the "exactly one plugin claims each file" guarantee below
    was never actually checked against them. Deriving the list from the entry
    points means it cannot drift again.
    """

    return iter_plugins()


def _mutations(original: bytes) -> list[tuple[str, bytes]]:
    """Produce a fixed set of corrupted variants of *original*.

    Seed is tied to the fixture bytes so results are deterministic.
    """
    rng = random.Random(int.from_bytes(original[:8] or b"\x00" * 8, "little"))

    muts: list[tuple[str, bytes]] = [
        ("empty", b""),
        ("one_byte", original[:1]),
        ("head_only", original[:32]),
        ("quarter", original[: len(original) // 4]),
        ("half", original[: len(original) // 2]),
        ("three_quarters", original[: 3 * len(original) // 4]),
        ("trailing_junk", original + rng.randbytes(1024)),
    ]

    # Flip ~1% of the bytes at fixed offsets.
    if len(original) > 128:
        flipped = bytearray(original)
        flip_count = max(1, len(flipped) // 100)
        for _ in range(flip_count):
            idx = rng.randrange(len(flipped))
            flipped[idx] ^= rng.randrange(1, 256)
        muts.append(("bitflip_1pct", bytes(flipped)))

        # Zero out the middle 1/3 of the file.
        zeroed = bytearray(original)
        start = len(zeroed) // 3
        end = 2 * len(zeroed) // 3
        for i in range(start, end):
            zeroed[i] = 0
        muts.append(("middle_zeroed", bytes(zeroed)))

    return muts


def _cases() -> list[tuple[str, str]]:
    """Flatten (fixture, mutation_name) for parametrize IDs."""
    out: list[tuple[str, str]] = []
    for fixture in _POSITIVE_FIXTURES:
        # We don't know mutation names yet without reading the file,
        # but the set is deterministic per fixture.  Enumerate them.
        path = FIXTURES_DIR / fixture
        for mut_name, _ in _mutations(path.read_bytes()):
            out.append((fixture, mut_name))
    return out


@pytest.mark.parametrize("fixture,mut_name", _cases(), ids=lambda v: v)
def test_corruption_never_crashes(fixture: str, mut_name: str, tmp_path: Path) -> None:
    """Every plugin must handle every corrupted variant without an
    uncaught exception."""
    original = (FIXTURES_DIR / fixture).read_bytes()
    muts = dict(_mutations(original))
    corrupted = muts[mut_name]

    target = tmp_path / Path(fixture).name
    target.write_bytes(corrupted)

    head = corrupted[:1024] if corrupted else b""

    for plugin in _all_plugins():
        # detect() must be a total function on any bytes.
        try:
            detected = plugin.detect(target, head)
        except Exception as exc:  # noqa: BLE001 -- this is the failure we're guarding against
            pytest.fail(f"{plugin.name}.detect() raised {type(exc).__name__} on {fixture}/{mut_name}: {exc}")

        if not detected:
            continue

        # If detect claimed the file, extract must either succeed with
        # structurally valid blobs, or raise ExtractError.  Anything else
        # is a crash we need to catch.
        try:
            blobs = list(plugin.extract(target))
        except ExtractError:
            continue  # acceptable: typed rejection
        except Exception as exc:  # noqa: BLE001
            pytest.fail(
                f"{plugin.name}.extract() raised {type(exc).__name__} (not ExtractError) on {fixture}/{mut_name}: {exc}"
            )

        for blob in blobs:
            assert isinstance(blob, GPUCodeBlob)
            assert blob.vendor  # non-empty
            assert blob.container_format  # non-empty
            assert blob.target_arch  # non-empty
