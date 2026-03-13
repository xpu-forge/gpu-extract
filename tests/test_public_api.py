# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pin the public surface.

Every item here was a real defect found in review: the protocol was not
exported, so a consumer could not name the type it was told to implement;
`iter_plugins()` was annotated `list[object]`, which made the README's own
example fail type-checking; and there was no single-call entry point, so every
user hand-rolled a loop with the head size baked in.
"""

from __future__ import annotations

from pathlib import Path

import gpu_extract
from gpu_extract import ExtractorPlugin, extract_blobs, iter_plugins

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

#: A three-entry CUDA 12.x fatbin: sm_80, sm_86 and sm_90 in one file. Committed
#: rather than synthesised, because what these tests are about is the sweep
#: producing the same answer as the loop a caller would write by hand, and a
#: builder shared with the tests would not prove that about a real container.
MULTI_FATBIN = FIXTURES / "cubins" / "saxpy_multi.fatbin"


def test_exports_the_protocol_it_tells_people_to_implement() -> None:
    assert "ExtractorPlugin" in gpu_extract.__all__
    assert all(isinstance(p, ExtractorPlugin) for p in iter_plugins())


def test_head_size_is_stated_once_and_matches_the_docs() -> None:
    assert gpu_extract.DETECT_HEAD_BYTES == 1024


def test_extract_blobs_matches_the_manual_loop() -> None:
    """The convenience function must not be a different code path.

    This and ``test_one_failing_extractor_does_not_stop_the_sweep`` below used
    to skip when ``saxpy_multi.fatbin`` was absent, and it was absent -- so the
    two behaviours the README sells were never exercised in CI. The fixture is
    9 KB and is now committed, and the skips are gone with it.
    """

    src = MULTI_FATBIN
    via_helper = [(b.vendor, b.target_arch, b.blob_id) for b in extract_blobs(src)]

    head = src.open("rb").read(gpu_extract.DETECT_HEAD_BYTES)
    manual = [
        (b.vendor, b.target_arch, b.blob_id)
        for plugin in iter_plugins()
        if plugin.detect(src, head)
        for b in plugin.extract(src)
    ]
    assert via_helper == manual
    assert len(via_helper) == 3
    assert [arch for _vendor, arch, _id in via_helper] == ["sm_80", "sm_86", "sm_90"]


def test_extract_blobs_is_quiet_on_an_unrecognised_file(tmp_path: Path) -> None:
    junk = tmp_path / "notes.txt"
    junk.write_bytes(b"nothing to see here\n" * 100)
    assert list(extract_blobs(junk)) == []


def test_one_failing_extractor_does_not_stop_the_sweep(tmp_path: Path) -> None:
    """A malformed container in a directory must not abort the rest."""

    class Exploding:
        name = "exploding"
        supported_extensions: set[str] = set()
        supported_magic_bytes: list[bytes] = []

        def detect(self, source_path: Path, content_head: bytes) -> bool:
            return True

        def extract(self, source_path: Path):  # type: ignore[no-untyped-def]
            raise gpu_extract.ExtractError("this container is broken")
            yield  # pragma: no cover -- generator marker

    src = MULTI_FATBIN
    plugins = [Exploding(), *iter_plugins()]
    blobs = list(extract_blobs(src, plugins=plugins))  # type: ignore[arg-type]
    assert len(blobs) == 3, "a failing extractor swallowed the working ones"
