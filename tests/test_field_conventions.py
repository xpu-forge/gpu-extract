# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Hold the cross-plugin field conventions to what types.py documents.

Both rules here were broken in ways that only showed up when someone tabulated
every plugin's output side by side: seven plugins put something other than
their own name in ``extraction_method``, so three different provenances
collapsed to "fatbin"; and two reported an engine (``falcon``, ``nvidia_gsp``)
where the field is documented to hold a silicon vendor, so filtering on
``vendor == "nvidia"`` dropped every firmware blob.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import gpu_extract

VENDORS = {"nvidia", "amd", "intel", "apple", "unknown"}


def _real_files() -> list[Path]:
    root = Path(__file__).resolve().parents[1] / "fixtures"
    found = [p for p in root.rglob("*") if p.is_file() and p.suffix != ".py"]
    extra = _external_corpus()
    if extra is not None:
        found += [p for p in extra.rglob("*") if p.is_file()]
    return found


def _external_corpus() -> "Path | None":
    """Optional corpus of real GPU binaries, if the runner has one.

    Set ``GPU_EXTRACT_CORPUS`` to a directory of real vendor binaries to widen
    these checks. Without it they run against the committed fixtures, which is
    enough to hold the conventions but covers fewer shapes.
    """

    import os

    raw = os.environ.get("GPU_EXTRACT_CORPUS")
    return Path(raw) if raw and Path(raw).is_dir() else None


def _blobs_with_plugin() -> list[tuple[str, object]]:
    out = []
    for path in _real_files():
        head = path.open("rb").read(gpu_extract.DETECT_HEAD_BYTES)
        for plugin in gpu_extract.iter_plugins():
            try:
                if not plugin.detect(path, head):
                    continue
                for blob in plugin.extract(path):
                    out.append((plugin.name, blob))
            except gpu_extract.ExtractError:
                pass
    return out


def test_extraction_method_is_always_the_plugin_that_produced_it() -> None:
    pairs = _blobs_with_plugin()
    if not pairs:
        pytest.skip("no corpus available")
    wrong = {
        f"{name} emitted extraction_method={blob.extraction_method!r}"
        for name, blob in pairs
        if blob.extraction_method != name
    }
    assert not wrong, "extraction_method must name the producing plugin:\n  " + "\n  ".join(sorted(wrong))


def test_vendor_is_a_silicon_vendor() -> None:
    pairs = _blobs_with_plugin()
    if not pairs:
        pytest.skip("no corpus available")
    bad = {blob.vendor for _, blob in pairs} - VENDORS
    assert not bad, f"vendor outside the documented domain: {sorted(bad)}"
