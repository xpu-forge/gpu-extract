# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The interchange type, and the parts of it that are a promise.

``to_dict`` / ``from_dict`` had zero test references anywhere in the suite.
They are the serialisation format -- the thing anything that persists a blob or
sends one over a wire is holding -- and the hardest part of this package to
change once someone depends on it. A round trip that silently dropped
``container_metadata``, or base64'd the bytes differently, would have been
found by a user rather than by CI.

The other tests here hold the parts of the field contract that ``types.py``
states and that are meant to be stable: the key names, the first element of
``extraction_path``, and ``extraction_method`` naming a plugin rather than a
route through one. The *shapes* of the later ``extraction_path`` elements are
documented as unstable and are deliberately not asserted -- pinning them now
would turn a known-inconsistent convention into a compatibility promise.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import pytest

import gpu_extract
from gpu_extract.types import GPUCodeBlob

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _blob(**overrides: object) -> GPUCodeBlob:
    fields: dict = {
        "vendor": "nvidia",
        "target_arch": "sm_80",
        "container_format": "fatbin_extracted",
        "source_artifact": Path("/tmp/app.elf"),
        "extraction_path": ["app.elf", ".nv_fatbin", "entry_0_sm_80"],
        "extraction_method": "fatbin",
        "container_metadata": {
            "fatbin_entry_index": 0,
            "fatbin_sm_version": 80,
            "extraction_variant": "fatbin",
            "nested": {"list": [1, 2, 3], "flag": True, "absent": None},
        },
    }
    fields.update(overrides)
    return GPUCodeBlob.from_bytes(b"\x7fELF" + bytes(range(256)) * 4, **fields)


# ---------------------------------------------------------------------------
# from_bytes
# ---------------------------------------------------------------------------


def test_from_bytes_computes_the_blob_id() -> None:
    raw = b"\x7fELF" + b"payload"
    blob = GPUCodeBlob.from_bytes(
        raw,
        vendor="amd",
        target_arch="gfx1100",
        container_format="amdgpu_co",
        source_artifact=Path("k.co"),
        extraction_path=["k.co"],
        extraction_method="amd_offload",
    )
    assert blob.blob_id == hashlib.sha256(raw).hexdigest()
    assert blob.raw_bytes == raw


def test_container_metadata_defaults_to_a_fresh_dict() -> None:
    """A shared mutable default would let one blob's metadata leak into every
    other blob ever constructed."""

    first = _blob(container_metadata={})
    second = _blob(container_metadata={})
    first.container_metadata["mine"] = True
    assert second.container_metadata == {}


# ---------------------------------------------------------------------------
# to_dict / from_dict
# ---------------------------------------------------------------------------


def test_round_trip_preserves_every_field() -> None:
    original = _blob()
    restored = GPUCodeBlob.from_dict(original.to_dict())

    assert restored == original
    assert restored.raw_bytes == original.raw_bytes
    assert restored.source_artifact == original.source_artifact
    assert isinstance(restored.source_artifact, Path), "source_artifact must come back as a Path, not a str"


def test_to_dict_is_json_safe() -> None:
    """The point of the base64 is that the result survives ``json.dumps``."""

    import json

    payload = json.dumps(_blob().to_dict())
    assert GPUCodeBlob.from_dict(json.loads(payload)) == _blob()


def test_the_serialised_key_names_are_the_ones_documented() -> None:
    """These names are the format. Renaming one is a breaking change, and this
    is where that has to be a deliberate edit rather than a refactor."""

    assert set(_blob().to_dict()) == {
        "blob_id",
        "vendor",
        "target_arch",
        "container_format",
        "raw_bytes_b64",
        "source_artifact",
        "extraction_path",
        "extraction_method",
        "container_metadata",
    }


def test_raw_bytes_are_base64_under_their_documented_key() -> None:
    blob = _blob()
    encoded = blob.to_dict()["raw_bytes_b64"]
    assert isinstance(encoded, str), "the encoded form must be a str, not bytes"
    assert base64.b64decode(encoded) == blob.raw_bytes


def test_from_dict_tolerates_absent_container_metadata() -> None:
    """The only optional key. A serialiser that omits an empty dict must still
    round-trip."""

    data = _blob(container_metadata={}).to_dict()
    del data["container_metadata"]
    assert GPUCodeBlob.from_dict(data).container_metadata == {}


def test_round_trip_does_not_alias_the_mutable_fields() -> None:
    """``from_dict`` must copy, or two blobs deserialised from one payload
    share a list and a dict.

    ``extraction_path`` was copied and ``container_metadata`` was not, so
    annotating one deserialised blob changed every other blob built from the
    same payload. The copy is shallow, like the list's -- a value nested inside
    the metadata is still shared, which is stated in ``types.py`` rather than
    asserted here.
    """

    data = _blob().to_dict()
    first = GPUCodeBlob.from_dict(data)
    first.extraction_path.append("mutated")
    first.container_metadata["mutated"] = True

    second = GPUCodeBlob.from_dict(data)
    assert "mutated" not in second.extraction_path
    assert "mutated" not in second.container_metadata


def test_to_dict_does_not_hand_out_the_live_metadata() -> None:
    """The mirror image: tagging the serialised form must not edit the blob."""

    blob = _blob()
    payload = blob.to_dict()
    payload["container_metadata"]["run_id"] = "abc"
    payload["extraction_path"].append("mutated")

    assert "run_id" not in blob.container_metadata
    assert "mutated" not in blob.extraction_path


@pytest.mark.parametrize("fixture", ["cubins/saxpy_multi.fatbin", "code_objects/saxpy_gfx940.co"])
def test_round_trip_of_a_blob_from_a_real_file(fixture: str) -> None:
    """Synthetic blobs cannot exercise the metadata real plugins attach --
    nested msgpack-decoded HSA dicts, section tables, kernel name lists."""

    blobs = list(gpu_extract.extract_blobs(FIXTURES / fixture))
    assert blobs
    for blob in blobs:
        assert GPUCodeBlob.from_dict(blob.to_dict()) == blob


# ---------------------------------------------------------------------------
# The field conventions types.py states
# ---------------------------------------------------------------------------


def _corpus_blobs() -> list[tuple[str, GPUCodeBlob]]:
    out = []
    for path in sorted(p for p in FIXTURES.rglob("*") if p.is_file() and p.suffix != ".py"):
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


@pytest.fixture(scope="module")
def corpus_blobs() -> list[tuple[str, GPUCodeBlob]]:
    blobs = _corpus_blobs()
    assert blobs, "no blobs extracted from fixtures/; these tests would be vacuous"
    return blobs


def test_extraction_path_starts_with_the_source_file_name(corpus_blobs: list[tuple[str, GPUCodeBlob]]) -> None:
    """The one part of ``extraction_path`` that *is* documented as fixed."""

    wrong = [
        f"{name}: {blob.extraction_path[0]!r} != {blob.source_artifact.name!r}"
        for name, blob in corpus_blobs
        if not blob.extraction_path or blob.extraction_path[0] != blob.source_artifact.name
    ]
    assert not wrong, "extraction_path must begin with the source file's name:\n  " + "\n  ".join(wrong)


def test_extraction_method_carries_no_path_suffix(corpus_blobs: list[tuple[str, GPUCodeBlob]]) -> None:
    """``types.py`` used to document a dotted suffix (``gsp_riscv.nested_elf``).

    Nothing emits one, and the convention moved to
    ``container_metadata["extraction_variant"]``. The documentation said
    otherwise for long enough that a consumer could have written a split on it.
    """

    dotted = {blob.extraction_method for _name, blob in corpus_blobs if "." in blob.extraction_method}
    assert not dotted, f"extraction_method carries a suffix: {sorted(dotted)}"


def test_the_route_a_blob_took_is_recorded_where_it_moved_to(
    corpus_blobs: list[tuple[str, GPUCodeBlob]],
) -> None:
    """The suffix went somewhere. Blobs from a plugin with more than one
    internal route must say which one they came from."""

    multi_route = {"macho_host", "pe_host", "host_elf", "gsp_riscv", "nvgi_vbios", "falcon", "tensorrt"}
    missing = [
        f"{name} blob from {blob.source_artifact.name}"
        for name, blob in corpus_blobs
        if name in multi_route and "extraction_variant" not in blob.container_metadata
    ]
    assert not missing, "no extraction_variant recorded for:\n  " + "\n  ".join(missing)


def test_target_arch_is_never_empty(corpus_blobs: list[tuple[str, GPUCodeBlob]]) -> None:
    """``"unknown"`` is the documented way to say nothing is known. An empty
    string is not, and reads as a missing field rather than a decided one."""

    blank = [name for name, blob in corpus_blobs if not blob.target_arch]
    assert not blank, f"blank target_arch from: {sorted(set(blank))}"
