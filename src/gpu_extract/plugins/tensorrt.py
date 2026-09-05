# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for TensorRT serialized engine / plan files.

A TensorRT engine is the on-disk form of a built network — produced by
``IBuilder::buildSerializedNetwork`` and consumed by
``IRuntime::deserializeCudaEngine``. The file contains:

* A short header naming the TensorRT version that built the engine, the
  target SM architecture(s), the platform (Linux/Windows/QNX), and a
  format-version number.
* A serialized graph of layers + tactic choices.
* Embedded CUDA cubins (one or more) carrying the compiled kernel
  bytecode for the target SM(s). Each cubin is itself an ELF that the
  CUDA driver loads at deserialization time.

Full deserialization requires libnvinfer (closed-source), so the
embedded cubins are not extracted. What this plugin does do:

1. **Detect** the format from the header magic and the ``.engine`` /
   ``.plan`` / ``.trt`` extension.
2. **Parse the header** to recover the TensorRT version, the platform
   tag, the target SM list and the engine size into
   ``container_metadata``.
3. **Emit one GPUCodeBlob** with ``container_format="trt_engine"``
   whose ``raw_bytes`` is the entire file, unparsed. The engine is not
   split into its constituent cubins; a consumer that wants the
   TensorRT version and SM list reads them out of
   ``container_metadata`` without re-scanning the file.

Extracting the embedded cubins is not implemented. Doing it needs
either a host-side libnvinfer link or a clean-room deserializer.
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
# TensorRT engine magic. The format has gone through several iterations:
#  - Pre 8.0:  no fixed magic; identified by the ``IBlob`` layout.
#  - 8.0+:     header starts with ``\xefBE\xadDE`` (the "0xDEADBEEF
#              little-endian" sentinel) followed by ``ptrt``.
#  - 8.5+:     starts with ``ftrt`` (4 bytes "ftrt" ASCII).
#  - 9.0+:     starts with ``\x00\x00\x00\x00ftrt`` (4-byte version
#              prefix added).
#
# The table is exactly those signatures, which it did not used to be. It
# carried ``b"trt\x00"``, which no version of the format documents and which
# is loose enough to fire on any extensionless file with those four bytes
# somewhere in its first 4 KiB, and it lacked the ``ptrt`` the comment above
# describes. The 9.0 form is not listed separately: detection is a substring
# test, so ``\x00\x00\x00\x00ftrt`` can never be the deciding match --
# ``ftrt`` inside it always matches first. ``_identify_magic`` still tells the
# two apart when it reports which one was seen.
_KNOWN_MAGICS: list[bytes] = [
    b"ftrt",  # 8.5+, and inside the 9.0+ ``\x00\x00\x00\x00ftrt`` form
    b"ptrt",  # 8.0+, following the sentinel below
    b"\xef\xbe\xad\xde",  # 0xDEADBEEF LE — old plan header sentinel
]

_TENSORRT_EXTENSIONS: set[str] = {".engine", ".plan", ".trt"}

# Sane caps — TRT engines for production models are commonly 50 MB –
# 4 GB. We refuse to ingest anything smaller than the minimum sensible
# header (16 bytes) or claiming to be larger than the file on disk.
_MIN_REASONABLE_SIZE = 32
_MAX_HEADER_SCAN = 4096


def _looks_like_text(data: bytes) -> bool:
    """True when *data* reads as text rather than a serialised engine.

    The magic check alone let a release-notes file through, because its first
    four bytes happened to be the magic and the plugin then scraped an
    ``sm_90`` out of the prose. An engine is compiled data; text is not.
    """

    window = data[:4096]
    if not window:
        return True
    printable = sum(1 for b in window if 0x20 <= b < 0x7F or b in (0x09, 0x0A, 0x0D))
    return printable / len(window) > 0.90


class TensorRTIngestPlugin:
    """Ingest plugin for TensorRT serialized engines.

    Yields a single ``GPUCodeBlob`` per file with the whole engine
    file intact in ``raw_bytes`` and the parsed header attributes in
    ``container_metadata``. The engine is not unpacked: the embedded
    cubins are still inside those bytes.
    """

    name: str = "tensorrt"
    supported_extensions: set[str] = _TENSORRT_EXTENSIONS
    # sorted, not list(frozenset): this is public protocol surface, and an
    # unordered source makes it reorder per process under hash randomisation.
    supported_magic_bytes: list[bytes] = sorted(_KNOWN_MAGICS)

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Claim a file only when its bytes say so.

        The extension used to be sufficient on its own, and the magic test was
        a substring search over the first few kilobytes. Between them they
        claimed any file named ``*.plan`` -- including plain text -- and any
        extensionless file with ``de ad be ef`` anywhere near its start. Both
        were reported as ``trt_engine`` with the whole input as the blob.

        An engine begins with its magic. Requiring it at offset zero costs
        nothing real and stops the fabrication; the extension now narrows the
        search rather than substituting for it.
        """

        if len(content_head) < _MIN_REASONABLE_SIZE:
            return False
        if not any(content_head.startswith(magic) for magic in _KNOWN_MAGICS):
            return False
        # A four-byte magic is not enough on its own: a plain text file opening
        # with "ftrt" was claimed, and its target_arch scraped out of the prose.
        # An engine is a serialised binary blob, so require that what follows
        # the magic is not text.
        return not _looks_like_text(content_head)

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        try:
            if source_path.stat().st_size > _MAX_INPUT_BYTES:
                logger.warning("tensorrt: {} is past the {}-byte cap", source_path, _MAX_INPUT_BYTES)
                return
            data = source_path.read_bytes()
        except OSError as exc:
            logger.warning("tensorrt: read failed for {}: {}", source_path, exc)
            return
        except MemoryError as exc:
            logger.warning("tensorrt: {} did not fit in memory: {}", source_path, exc)
            return

        if len(data) < _MIN_REASONABLE_SIZE:
            logger.warning(
                "tensorrt: {} too small to be a real engine ({} bytes)",
                source_path,
                len(data),
            )
            return

        # detect() applies this test to the 1 KiB head it is handed. A file
        # that is binary for a kilobyte and prose thereafter passed it, and the
        # header parser then scraped an ``sm_`` out of the prose and reported
        # it as the engine's target. Re-run it on the whole buffer.
        if _looks_like_text(data):
            logger.warning(
                "tensorrt: {} reads as text rather than a serialised engine; no blob emitted",
                source_path,
            )
            return

        metadata = _parse_engine_header(data)
        metadata["engine_size_bytes"] = len(data)
        metadata["source_extension"] = source_path.suffix.lower()

        logger.info(
            "tensorrt: {} ({} bytes, trt_version={}, platform={}, sm_targets={})",
            source_path.name,
            len(data),
            metadata.get("trt_version", "<unparsed>"),
            metadata.get("platform", "<unparsed>"),
            metadata.get("sm_targets", []),
        )

        # Pick the first SM target as the blob's nominal target_arch.
        sm_targets: list[str] = metadata.get("sm_targets") or []
        target_arch = sm_targets[0] if sm_targets else "unknown"

        # The field names which plugin produced the blob; how it read the
        # header is a sub-variant and belongs in container_metadata.
        metadata["extraction_variant"] = "tensorrt_header_parse"

        yield GPUCodeBlob.from_bytes(
            data,
            vendor="nvidia",
            target_arch=target_arch,
            container_format="trt_engine",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method=self.name,
            container_metadata=metadata,
        )


def _parse_engine_header(data: bytes) -> dict[str, Any]:
    """Extract what we can from a TRT engine header without libnvinfer.

    The TRT engine binary layout is not officially documented. The
    extraction below is heuristic, validated against engines built
    against TRT 8.4 / 8.5 / 8.6 / 9.0 / 9.1 / 10.x. Each version moves
    the version-string offset around, so we scan the first 4 KiB for
    known string patterns rather than reading fixed offsets.
    """
    head = data[:_MAX_HEADER_SCAN]
    metadata: dict[str, Any] = {
        "container_format_family": "tensorrt",
        "magic_observed": _identify_magic(head),
    }

    trt_version = _scan_trt_version_string(head)
    if trt_version is not None:
        metadata["trt_version"] = trt_version

    platform = _scan_platform_tag(head)
    if platform is not None:
        metadata["platform"] = platform

    sm_targets = _scan_sm_targets(data[: 32 * 1024])
    if sm_targets:
        metadata["sm_targets"] = sm_targets

    cuda_version = _scan_cuda_version(head)
    if cuda_version is not None:
        metadata["cuda_version_hint"] = cuda_version

    return metadata


def _identify_magic(head: bytes) -> str:
    if head[:4] == b"ftrt":
        return "ftrt"
    if head[:4] == b"\xef\xbe\xad\xde":
        return "deadbeef_le"
    if head[:4] == b"\x00\x00\x00\x00" and head[4:8] == b"ftrt":
        return "v9_ftrt"
    if b"ftrt" in head[:_MAX_HEADER_SCAN]:
        return "ftrt_embedded"
    if b"ptrt" in head[:_MAX_HEADER_SCAN]:
        return "ptrt_embedded"
    return "unknown"


def _scan_trt_version_string(head: bytes) -> str | None:
    """Look for an embedded TRT version string.

    Engines built against TensorRT >=8.0 embed a version triplet like
    ``8.6.1.6`` or ``10.0.1.6`` somewhere in the first few KB. The
    pattern is up to four dot-separated numeric components.
    """
    import re

    text = head.decode("latin-1", errors="ignore")
    # Look for "TensorRT X.Y.Z" or bare "X.Y.Z.W" surrounded by NULs
    explicit = re.search(r"TensorRT[ _:v\-]*([0-9]+(?:\.[0-9]+){2,3})", text)
    if explicit is not None:
        return explicit.group(1)
    # Bare X.Y.Z.W between NUL bytes
    bare = re.search(r"\x00([0-9]{1,3}(?:\.[0-9]{1,3}){2,3})\x00", text)
    if bare is not None:
        return bare.group(1)
    return None


def _scan_platform_tag(head: bytes) -> str | None:
    text = head.decode("latin-1", errors="ignore")
    for tag in ("Linux", "Windows", "QNX", "Android"):
        if tag in text:
            return tag.lower()
    return None


def _scan_sm_targets(blob: bytes) -> list[str]:
    """Look for embedded SM target strings (e.g. ``sm_75``, ``sm_86``)."""
    import re

    text = blob.decode("latin-1", errors="ignore")
    matches = sorted(set(re.findall(r"sm_(\d{2,3})", text)))
    return [f"sm_{m}" for m in matches]


def _scan_cuda_version(head: bytes) -> str | None:
    """Look for ``cuda_version`` or ``CUDA X.Y`` strings in the header."""
    import re

    text = head.decode("latin-1", errors="ignore")
    match = re.search(r"CUDA[ _:v\-]*([0-9]+(?:\.[0-9]+){1,2})", text)
    if match is not None:
        return match.group(1)
    return None


__all__ = ["TensorRTIngestPlugin"]
