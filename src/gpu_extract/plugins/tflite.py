# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for TensorFlow Lite (.tflite) model files.

TFLite uses Google's FlatBuffers format. The file identifier ``TFL3``
sits at byte offset 4 of the file (the standard FlatBuffers
file-identifier convention: 4-byte root offset, then 4-byte file
identifier). The schema is publicly documented (``schema.fbs`` in the
tensorflow repository) but does not contain any GPU code — kernels
run via the GPU delegate at execution time, not from the .tflite
itself.

This plugin recognizes the format and parses the schema version and
file identifier. Like ONNX it yields zero ``GPUCodeBlob``s — there is
no GPU code in the file to hand back — and logs what it parsed, which
is enough to tell a caller that a TFLite model was seen and which
schema version it uses.

FlatBuffers parsing is done by hand to avoid a dependency on the
``flatbuffers`` package for the sake of two fields. Only the root
offset and the file identifier are decoded.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

from gpu_extract.types import GPUCodeBlob

_TFLITE_EXTENSIONS: set[str] = {".tflite", ".lite"}
_TFLITE_IDENTIFIER = b"TFL3"
_TFLITE_IDENTIFIER_OFFSET = 4

# FlatBuffers minimum size: root offset (4B) + identifier (4B) + at
# least one table header. Real models are tens of KB minimum.
_MIN_REASONABLE_SIZE = 32


# Refuse rather than die. A bare read_bytes() on a huge sparse file raises
# MemoryError, which is not an ExtractError, so it escapes extract_blobs()
# and ends the caller's directory sweep on the first bad file. The hardened
# plugins here all cap before they read; these were the stragglers.
_MAX_TFLITE_BYTES = 2147483648


class TfliteIngestPlugin:
    """Detection-only ingest plugin for TFLite model files.

    Yields zero ``GPUCodeBlob``s. TFLite is a model description, not a
    GPU code container; kernels are emitted at runtime by the TFLite
    interpreter + GPU delegate (Hexagon, OpenCL, NNAPI, Core ML, etc.).
    """

    name: str = "tflite"
    supported_extensions: set[str] = _TFLITE_EXTENSIONS
    supported_magic_bytes: list[bytes] = [_TFLITE_IDENTIFIER]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        if len(content_head) < _MIN_REASONABLE_SIZE:
            return False
        # The FlatBuffers file identifier at offset 4 is the canonical
        # identification method per the spec, and it is four bytes at a fixed
        # position -- there is no reason to accept an extension instead of it.
        # Doing so meant anything named *.tflite was claimed sight unseen.
        return (
            len(content_head) >= _TFLITE_IDENTIFIER_OFFSET + len(_TFLITE_IDENTIFIER)
            and content_head[_TFLITE_IDENTIFIER_OFFSET : _TFLITE_IDENTIFIER_OFFSET + len(_TFLITE_IDENTIFIER)]
            == _TFLITE_IDENTIFIER
        )

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            logger.warning("tflite: cannot stat {}: {}", source_path, exc)
            return
        if size > _MAX_TFLITE_BYTES:
            logger.warning(
                "tflite: {} is {} bytes, past the {}-byte cap; not reading it",
                source_path,
                size,
                _MAX_TFLITE_BYTES,
            )
            return

        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            logger.warning("tflite: read failed for {}: {}", source_path, exc)
            return
        except MemoryError:
            logger.warning("tflite: {} is too large to read", source_path)
            return

        if len(raw) < _MIN_REASONABLE_SIZE:
            logger.warning(
                "tflite: {} too small to be a real model ({} bytes)",
                source_path,
                len(raw),
            )
            return

        metadata = _parse_tflite_top_level(raw)
        metadata["model_size_bytes"] = len(raw)

        logger.info(
            "tflite: {} ({} bytes, schema_version={}, identifier={}); no GPU code present, no blobs emitted",
            source_path.name,
            len(raw),
            metadata.get("schema_version", "<unparsed>"),
            metadata.get("file_identifier", "<unparsed>"),
        )
        return
        yield  # pragma: no cover -- unreachable, see safetensors pattern


def _parse_tflite_top_level(raw: bytes) -> dict[str, Any]:
    """Extract the TFLite schema version and file identifier.

    FlatBuffers root layout:
        [0:4]   root_offset (uint32_le) — offset to the root Model table
        [4:8]   file_identifier (4 bytes, ``TFL3``)
        [root_offset...]  root Model table

    The Model table's first uint32 field is ``version`` (schema version).
    Reading deeper into the table requires walking the vtable; we only
    look at the top fields here.
    """
    metadata: dict[str, Any] = {"container_format_family": "tflite"}

    if len(raw) < 8:
        return metadata

    metadata["file_identifier"] = raw[_TFLITE_IDENTIFIER_OFFSET : _TFLITE_IDENTIFIER_OFFSET + 4].decode(
        "ascii", errors="replace"
    )

    root_offset = struct.unpack_from("<I", raw, 0)[0]
    if not (0 < root_offset < len(raw) - 4):
        return metadata

    # Reaching the Model table's version field properly means following
    # the back-pointer at root_offset to the vtable and walking it. We do
    # not: the file identifier already encodes the schema version (TFL3 ->
    # 3), so the version is read off the identifier instead. root_offset
    # is validated above only as a sanity check that the file is a
    # plausible FlatBuffer.
    metadata["schema_version"] = _extract_schema_version_from_identifier(metadata["file_identifier"])
    return metadata


def _extract_schema_version_from_identifier(identifier: str) -> int | None:
    """Map the 4-byte FlatBuffers identifier to a schema version."""
    if identifier == "TFL3":
        return 3
    if identifier.startswith("TFL"):
        try:
            return int(identifier[3])
        except ValueError:
            return None
    return None


__all__ = ["TfliteIngestPlugin"]
