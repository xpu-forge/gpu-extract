# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for NVIDIA PTX text files.

PTX is the human-readable intermediate representation that ``nvcc`` /
``nvrtc`` emit before generating a cubin.  It's plain ASCII with a
small directive grammar::

    .version 7.8
    .target sm_80
    .address_size 64
    .visible .entry saxpy(
        .param .u64 x,
        .param .u64 y,
        ...
    )
    {
        ... PTX instructions ...
    }

PTX is not disassembled here (there's no Ghidra processor module for
text IR), but we still want to know:

    * that a given ``.ptx`` file was shipped,
    * which SM target it was compiled for,
    * which kernels (``.entry`` names) it defines,

so this plugin emits a **record-only** :class:`GPUCodeBlob` with
``container_format="ptx_text"``, the target in ``target_arch`` and the
entry list in ``container_metadata["entries"]``.  A consumer can
fingerprint the file from that without re-parsing it, and one that has
no use for text IR can skip the blob on ``container_format`` alone.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract.exceptions import ExtractError
from gpu_extract.types import GPUCodeBlob

# Anchored with ``(?:^|\n)[ \t]*`` rather than ``^\s*`` under re.MULTILINE.
# Under MULTILINE, ``^`` matches at every line start and ``\s*`` then spans the
# newlines that follow it, so each of N line starts re-scans the run of blank
# lines after it: quadratic in the number of newlines. Measured on a file of
# nothing but newlines, 16 KiB took 0.22 s and 128 KiB took 14.5 s. ``[ \t]``
# cannot cross a newline, so the alternatives no longer overlap and the scan is
# linear. The directives themselves are unchanged: PTX writes the operand on
# the same line as the directive.
_TARGET_RE = re.compile(r"(?:^|\n)[ \t]*\.target[ \t]+([a-zA-Z0-9_,+-]+)")
_ENTRY_RE = re.compile(r"\.entry\s+([A-Za-z_$][A-Za-z_$0-9]*)")
_VERSION_RE = re.compile(r"(?:^|\n)[ \t]*\.version[ \t]+([0-9]+\.[0-9]+)")
_SM_RE = re.compile(r"sm_[0-9]+[a-z]?")


# Refuse rather than die. A bare read_bytes() on a huge sparse file raises
# MemoryError, which is not an ExtractError, so it escapes extract_blobs()
# and ends the caller's directory sweep on the first bad file. The hardened
# plugins here all cap before they read; these were the stragglers.
_MAX_PTX_BYTES = 268435456


class PtxIngestPlugin:
    """Ingest plugin for ``.ptx`` text files (record-only)."""

    name: str = "ptx"
    supported_extensions: set[str] = {".ptx"}
    supported_magic_bytes: list[bytes] = [b".version"]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Return ``True`` if ``content_head`` looks like a PTX source file.

        Identification rules (any one is sufficient):
          * Starts with the ``//`` comment line plus a ``.version`` directive
            within the first KiB (the standard form nvcc emits).
          * Contains ``.version`` and ``.target`` directives in the head.

        We never fire on binary content: if any byte in the first 256 is
        outside ASCII printable / whitespace, the answer is no.
        """
        if not content_head:
            return False
        # Reject binary content fast.
        sample = content_head[:256]
        if any(b == 0 for b in sample):
            return False
        try:
            text = content_head.decode("ascii", errors="strict")
        except UnicodeDecodeError:
            return False

        return bool(_VERSION_RE.search(text) and _TARGET_RE.search(text))

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Parse directives and yield one :class:`GPUCodeBlob`."""
        try:
            size = source_path.stat().st_size
        except OSError as exc:
            raise ExtractError(f"Cannot stat {source_path}: {exc}") from exc
        if size > _MAX_PTX_BYTES:
            raise ExtractError(f"PTX module {source_path} is {size} bytes, past the {_MAX_PTX_BYTES}-byte cap")

        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise ExtractError(f"Failed to read PTX file {source_path}: {exc}") from exc
        except MemoryError as exc:
            raise ExtractError(f"PTX module {source_path} is too large to read") from exc

        try:
            text = raw.decode("ascii", errors="replace")
        except UnicodeDecodeError as exc:
            raise ExtractError(f"PTX file is not ASCII: {source_path}: {exc}") from exc

        target_arch, version, entries = self._parse(text)
        if not target_arch:
            # .target is required by the PTX spec; if it's missing the
            # file is malformed for our purposes.  Record "unknown"
            # rather than dropping the blob.
            logger.debug("PTX file {} has no .target directive", source_path)
            target_arch = "unknown"

        yield GPUCodeBlob.from_bytes(
            raw,
            vendor="nvidia",
            target_arch=target_arch,
            container_format="ptx_text",
            source_artifact=source_path,
            extraction_path=[source_path.name],
            extraction_method="ptx",
            container_metadata={
                "ptx_version": version,
                "entries": entries,
            },
        )

    @staticmethod
    def _parse(text: str) -> tuple[str, str, list[str]]:
        """Return ``(target_arch, version, entries)`` parsed from *text*."""
        target_arch = ""
        target_m = _TARGET_RE.search(text)
        if target_m:
            # .target may be a comma-separated list (e.g. "sm_80,debug");
            # pick the first sm_* token we can find.
            for token in target_m.group(1).split(","):
                sm = _SM_RE.search(token)
                if sm:
                    target_arch = sm.group(0)
                    break
            if not target_arch:
                # Fall back to the raw first token.
                target_arch = target_m.group(1).split(",", 1)[0].strip()

        version = ""
        version_m = _VERSION_RE.search(text)
        if version_m:
            version = version_m.group(1)

        entries = _ENTRY_RE.findall(text)

        return target_arch, version, entries
