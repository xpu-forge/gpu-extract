# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for ONNX (Open Neural Network Exchange) model files.

ONNX is a protobuf-encoded ``ModelProto`` describing a neural network
as a graph of operators. Like safetensors, ONNX carries the model
description and weight tensors but no GPU code — kernels are
generated at runtime by ONNX Runtime / TensorRT / OpenVINO / etc.

This plugin recognizes the format and parses the top-level metadata
(ir_version, producer name and version, opset imports), but yields no
blobs: there is no GPU code in the file to hand back. The parsed
fields are logged, which is enough to tell a caller that an ONNX model
was seen and which toolchain produced it.

The protobuf parse is hand-rolled to avoid a dependency on the ``onnx``
Python package, which pulls in protobuf and numpy for the sake of five
top-level fields. Only those fields are decoded; the operator graph is
left opaque.

Detection runs that same parse. It used to be a single-byte guess -- any
file of at least 64 bytes whose first byte was one of seven protobuf tag
values, plus an unconditional yes for anything named ``*.onnx`` -- which
claimed a safetensors checkpoint whose header length happened to end in
``0x08``, a TensorRT engine, Falcon firmware, and a cubin someone had
renamed. :func:`_looks_like_model_proto` instead decodes the leading
top-level fields and requires them to be a ``ModelProto``: known field
numbers, real wire types, ascending order, ``ir_version`` first and
within range, lengths that fit the file. The extension is no longer a
bypass; it only ever meant "this content check is worth running".
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

from gpu_extract.types import GPUCodeBlob

# A file is not something to load into memory on the strength of a name or a
# four-byte magic. ``read_bytes()`` on a 3 GiB sparse file raises
# ``MemoryError``, which is not an ``ExtractError``, so it escaped
# ``extract_blobs()`` and ended the caller's directory sweep on the first bad
# file rather than skipping it.
_MAX_INPUT_BYTES = 2 * 1024 * 1024 * 1024
_ONNX_EXTENSIONS: set[str] = {".onnx"}

# Sane caps. Real ONNX models in production range from 1 MB (MobileNet)
# to 200 GB (large-scale language models). The minimum sensible model
# is ~64 bytes (graph with a single operator). Below that we refuse.
_MIN_REASONABLE_SIZE = 64
_HEADER_SCAN = 16 * 1024

# Detection reads only the leading scalar fields; ``graph`` is field 7 and
# everything that identifies the producer comes before it.
_DETECT_SCAN = 512

# ``ModelProto`` top-level field numbers (onnx.proto): ir_version(1),
# producer_name(2), producer_version(3), domain(4), model_version(5),
# doc_string(6), graph(7), opset_import(8), metadata_props(14),
# training_info(20), functions(25). A tag naming anything else is not a
# ModelProto, whatever else it may be.
_MODEL_PROTO_FIELDS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 14, 20, 25})

# Wire types that still exist. 3 and 4 (start/end group) were dropped in
# proto3 and never appear in ONNX; 6 and 7 have never been assigned.
_VALID_WIRE_TYPES: frozenset[int] = frozenset({0, 1, 2, 5})

# ``onnx.IR_VERSION`` is 11 at the time of writing and moves by one every
# few releases. A stream claiming hundreds is a foreign format whose first
# bytes happened to decode as field 1.
_MAX_PLAUSIBLE_IR_VERSION = 20

# Two top-level fields must parse. Every real ModelProto carries
# ``ir_version`` *and* a mandatory ``graph``, and it is the second field
# that separates a model from a file whose first byte is merely 0x08: a
# safetensors header length, a TensorRT sentinel and a Falcon word all run
# into a NUL (an impossible tag) within two or three bytes.
_MIN_PARSED_FIELDS = 2


class OnnxIngestPlugin:
    """Detection-only ingest plugin for ``.onnx`` model files.

    Yields zero ``GPUCodeBlob``s — ONNX is a model description, not a
    GPU code container. The parsed protobuf top-level fields are logged
    and nothing else is returned.
    """

    name: str = "onnx"
    supported_extensions: set[str] = _ONNX_EXTENSIONS
    # ONNX has no fixed magic; detect() relies on the extension OR a
    # heuristic protobuf-shape check on the first bytes.
    supported_magic_bytes: list[bytes] = []

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` only when the head really parses as a ``ModelProto``.

        The ``.onnx`` extension is *not* a shortcut past this: a renamed
        cubin is still a cubin. It only decides that the content check is
        worth running at all, which for this format it always is, since
        ONNX has no magic number to pre-filter on.
        """
        if len(content_head) < _MIN_REASONABLE_SIZE:
            return False
        return _looks_like_model_proto(content_head, _file_size(source_path))

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        try:
            if source_path.stat().st_size > _MAX_INPUT_BYTES:
                logger.warning("onnx: {} is past the {}-byte cap", source_path, _MAX_INPUT_BYTES)
                return
            raw = source_path.read_bytes()
        except OSError as exc:
            logger.warning("onnx: read failed for {}: {}", source_path, exc)
            return
        except MemoryError as exc:
            logger.warning("onnx: {} did not fit in memory: {}", source_path, exc)
            return

        if len(raw) < _MIN_REASONABLE_SIZE:
            logger.warning(
                "onnx: {} too small to be a real model ({} bytes)",
                source_path,
                len(raw),
            )
            return

        metadata = _parse_onnx_top_level(raw[:_HEADER_SCAN])
        metadata["model_size_bytes"] = len(raw)

        logger.info(
            "onnx: {} ({} bytes, ir_version={}, producer={}, opset={}); no GPU code present, no blobs emitted",
            source_path.name,
            len(raw),
            metadata.get("ir_version", "<unparsed>"),
            metadata.get("producer_name", "<unparsed>"),
            metadata.get("opset_imports", []),
        )
        return
        yield  # pragma: no cover -- unreachable, see safetensors pattern


def _parse_onnx_top_level(head: bytes) -> dict[str, Any]:
    """Hand-rolled protobuf parser for the top-level ``ModelProto``
    fields we care about.

    ``ModelProto`` field numbers (from the ONNX schema):
        1 ir_version (int64)
        2 producer_name (string)
        3 producer_version (string)
        4 domain (string)
        5 model_version (int64)
        6 doc_string (string)
        7 graph (ModelProto.Graph) -- we skip
        8 opset_import (repeated OperatorSetIdProto)
       14 metadata_props (repeated StringStringEntryProto)
    """
    metadata: dict[str, Any] = {"container_format_family": "onnx"}
    opset_imports: list[dict[str, Any]] = []
    pos = 0
    end = len(head)
    while pos < end:
        try:
            tag, pos = _decode_varint(head, pos)
        except ValueError:
            break
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            try:
                value, pos = _decode_varint(head, pos)
            except ValueError:
                break
            if field_num == 1:
                metadata["ir_version"] = value
            elif field_num == 5:
                metadata["model_version"] = value
        elif wire_type == 2:  # length-delimited
            try:
                length, pos = _decode_varint(head, pos)
            except ValueError:
                break
            if pos + length > end:
                break
            chunk = head[pos : pos + length]
            pos += length
            if field_num == 2:
                metadata["producer_name"] = chunk.decode("utf-8", errors="replace")
            elif field_num == 3:
                metadata["producer_version"] = chunk.decode("utf-8", errors="replace")
            elif field_num == 4:
                metadata["domain"] = chunk.decode("utf-8", errors="replace")
            elif field_num == 8:
                opset = _parse_opset_import(chunk)
                if opset is not None:
                    opset_imports.append(opset)
        elif wire_type == 1:  # 64-bit fixed
            pos += 8
        elif wire_type == 5:  # 32-bit fixed
            pos += 4
        else:
            # Unknown wire type — bail rather than guess.
            break

    if opset_imports:
        metadata["opset_imports"] = opset_imports
    return metadata


def _parse_opset_import(chunk: bytes) -> dict[str, Any] | None:
    """OperatorSetIdProto: field 1 domain (string), field 2 version (int64)."""
    result: dict[str, Any] = {}
    pos = 0
    end = len(chunk)
    while pos < end:
        try:
            tag, pos = _decode_varint(chunk, pos)
        except ValueError:
            return None
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            try:
                value, pos = _decode_varint(chunk, pos)
            except ValueError:
                return None
            if field_num == 2:
                result["version"] = value
        elif wire_type == 2:
            try:
                length, pos = _decode_varint(chunk, pos)
            except ValueError:
                return None
            if pos + length > end:
                return None
            sub = chunk[pos : pos + length]
            pos += length
            if field_num == 1:
                result["domain"] = sub.decode("utf-8", errors="replace") or "ai.onnx"
        else:
            return None
    return result if result else None


def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Decode a single protobuf varint. Returns (value, new_pos)."""
    value = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")
    raise ValueError("varint truncated")


def _file_size(source_path: Path) -> int | None:
    """Return the file's size, or ``None`` when it cannot be had.

    Used only to bound a declared field length. ``stat`` is cheap enough for
    ``detect``; a failure here weakens the check rather than failing it.
    """
    try:
        return source_path.stat().st_size
    except OSError:
        return None


def _looks_like_model_proto(head: bytes, file_size: int | None = None) -> bool:
    """Return whether *head* decodes as the start of an ONNX ``ModelProto``.

    Walks the leading top-level fields the way :func:`_parse_onnx_top_level`
    does, but judges rather than collects. A stream passes only if:

    * the first field is ``ir_version`` itself -- field 1 *as a varint*,
      tag byte ``0x08`` exactly.  Every exporter sets it, and pinning the
      wire type matters: field 1 length-delimited is tag ``0x0A``, which is
      also how every text file that opens with a newline begins;
    * every tag names a real ``ModelProto`` field with a real wire type;
    * field numbers do not go backwards, which is the order protobuf
      serialises them in;
    * declared lengths fit inside the file; and
    * at least :data:`_MIN_PARSED_FIELDS` fields decode.

    A NUL where a tag should be ends the walk rather than failing it: field
    number 0 is not legal, so those bytes are trailing padding, and the
    fields already read still stand.
    """
    pos = 0
    end = min(len(head), _DETECT_SCAN)
    limit = file_size if file_size is not None else len(head)
    parsed = 0
    previous_field = 0

    while pos < end:
        if head[pos] == 0x00:
            break
        try:
            tag, pos = _decode_varint(head, pos)
        except ValueError:
            break

        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type not in _VALID_WIRE_TYPES or field_num not in _MODEL_PROTO_FIELDS:
            return False
        if field_num < previous_field:
            return False
        if parsed == 0 and (field_num, wire_type) != (1, 0):
            # The first field must be ir_version itself -- field 1, varint,
            # tag byte 0x08 exactly. Field 1 as a *length-delimited* field is
            # tag 0x0A, which is also the first byte of any text file
            # beginning with a newline, and that is not a model.
            return False
        previous_field = field_num

        if wire_type == 0:
            try:
                value, pos = _decode_varint(head, pos)
            except ValueError:
                break
            if field_num == 1 and not 1 <= value <= _MAX_PLAUSIBLE_IR_VERSION:
                return False
        elif wire_type == 2:
            try:
                length, pos = _decode_varint(head, pos)
            except ValueError:
                break
            if pos + length > limit:
                return False
            # The payload may run past the head we were given -- ``graph`` is
            # most of the file -- so stepping over it simply ends the walk.
            pos += length
        elif wire_type == 1:
            pos += 8
        else:  # wire_type == 5
            pos += 4

        parsed += 1
        if parsed >= _MIN_PARSED_FIELDS:
            return True

    return parsed >= _MIN_PARSED_FIELDS


__all__ = ["OnnxIngestPlugin"]
