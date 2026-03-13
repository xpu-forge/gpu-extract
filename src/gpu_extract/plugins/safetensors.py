# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for HuggingFace ``.safetensors`` model files.

The safetensors format is a 64-bit little-endian header length, then
a JSON metadata header naming each tensor (dtype + shape +
data_offsets), then raw tensor bytes. By design it contains no
executable code; it's the "weights" format that replaced pickle-
based PyTorch checkpoints for distributing model weights safely.

This plugin recognizes the format and logs the producing framework and
the tensor count recovered from the JSON header. It yields **zero**
GPUCodeBlobs — there is no GPU code to extract — so the record is the
log line: a known model container was seen, and this is what its header
said.

Handing the tensor inventory back to the caller as structured data,
rather than only logging it, is not implemented yet. The plugin is
detection-only today.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract.types import GPUCodeBlob

_HEADER_LEN_BYTES = 8
_MAX_REASONABLE_HEADER = 100 * 1024 * 1024  # 100 MiB — far beyond any real header


class SafetensorsIngestPlugin:
    """Ingest plugin for HuggingFace ``.safetensors`` model files.

    Detection is via the 8-byte LE header-length + the JSON open-brace
    at byte 8. No magic number is reserved — safetensors uses an
    implicit "structural" identification. The plugin therefore
    requires the file extension to be ``.safetensors`` OR the first
    bytes to parse as a sane safetensors header (sanity-clamped to
    100 MiB to reject random gibberish).
    """

    name: str = "safetensors"
    supported_extensions: set[str] = {".safetensors"}
    # No fixed magic prefix; detect() reads the first 9 bytes and
    # validates structurally.
    supported_magic_bytes: list[bytes] = []

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        if len(content_head) < _HEADER_LEN_BYTES + 1:
            return False
        # Trust the extension when present.
        if source_path.suffix.lower() == ".safetensors":
            header_len = struct.unpack_from("<Q", content_head, 0)[0]
            return bool(1 <= header_len <= _MAX_REASONABLE_HEADER)
        # Without the extension, require the JSON open-brace at byte 8
        # AND a sane header length.
        header_len = struct.unpack_from("<Q", content_head, 0)[0]
        if not (1 <= header_len <= _MAX_REASONABLE_HEADER):
            return False
        first_after_header_len = content_head[_HEADER_LEN_BYTES : _HEADER_LEN_BYTES + 1]
        return first_after_header_len == b"{"

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Parse the safetensors header and log model metadata.

        Yields no blobs — safetensors contains no executable code, just
        tensor weights. Returning the parsed metadata to the caller as
        structured data is not implemented yet.
        """

        try:
            with source_path.open("rb") as fh:
                raw_header_len = fh.read(_HEADER_LEN_BYTES)
                if len(raw_header_len) < _HEADER_LEN_BYTES:
                    logger.warning(
                        "safetensors: {} truncated (no 8-byte header length)",
                        source_path,
                    )
                    return
                header_len = struct.unpack("<Q", raw_header_len)[0]
                if header_len > _MAX_REASONABLE_HEADER:
                    logger.warning(
                        "safetensors: {} header length {} exceeds sanity cap",
                        source_path,
                        header_len,
                    )
                    return
                header_bytes = fh.read(header_len)
                if len(header_bytes) < header_len:
                    logger.warning(
                        "safetensors: {} truncated (header expected {} bytes, got {})",
                        source_path,
                        header_len,
                        len(header_bytes),
                    )
                    return
        except OSError as exc:
            logger.warning("safetensors: read failed for {}: {}", source_path, exc)
            return

        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("safetensors: {} JSON parse failed: {}", source_path, exc)
            return
        except RecursionError:
            # json's decoder recurses per nesting level, so a header of
            # nothing but brackets exhausts the stack. A 400 KB run of "["
            # was enough.
            logger.warning("safetensors: {} header nests too deeply to parse", source_path)
            return

        # A safetensors header is a JSON *object*. Valid JSON that is not one
        # -- ``[]``, ``1234``, ``"x"``, ``null`` -- reached the lines below and
        # raised AttributeError or TypeError from a ten-byte file.
        if not isinstance(header, dict):
            logger.warning(
                "safetensors: {} header is JSON {}, not an object; nothing to report",
                source_path,
                type(header).__name__,
            )
            return

        tensor_count = sum(1 for k in header if k != "__metadata__")
        framework_meta = header.get("__metadata__") or {}
        if not isinstance(framework_meta, dict):
            logger.warning(
                "safetensors: {} __metadata__ is {}, not an object", source_path, type(framework_meta).__name__
            )
            framework_meta = {}
        framework = framework_meta.get("format", "<unspecified>")
        logger.info(
            "safetensors: {} (framework={}, {} tensors, header={} bytes); no GPU code present, " "no blobs emitted",
            source_path.name,
            framework,
            tensor_count,
            header_len,
        )
        return
        # Generator with no yields: caller sees zero blobs. The
        # function returning rather than yielding still leaves
        # the IngestPlugin protocol happy (the return type is
        # Iterator[GPUCodeBlob] — an empty generator).
        yield  # pragma: no cover -- unreachable
