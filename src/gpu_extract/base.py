# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The protocol every extractor implements.

An ingest plugin knows how to detect and extract GPU code blobs from a
particular container format (e.g. standalone cubin, NVIDIA fatbin, host
ELF with embedded GPU sections).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

from gpu_extract.types import GPUCodeBlob


@runtime_checkable
class ExtractorPlugin(Protocol):
    """Protocol for container extractors.

    Implementations must provide:

    Attributes:
        name: Short unique identifier for the plugin (e.g. ``"cubin"``).
        supported_extensions: File extensions this plugin can handle
            (e.g. ``{".cubin"}``).  Include ``""`` for extensionless files.
        supported_magic_bytes: List of magic byte prefixes that *may*
            indicate a compatible file.  Used for fast pre-filtering.

    Methods:
        detect: Quick check whether the plugin can handle a given file.
        extract: Yield zero or more :class:`GPUCodeBlob` instances from
            the source artifact.
    """

    name: str
    supported_extensions: set[str]
    supported_magic_bytes: list[bytes]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        """Quick detection whether this plugin can handle the input.

        Parameters
        ----------
        source_path:
            Path to the input artifact.
        content_head:
            The first bytes of the file, so a plugin can sniff magic
            without reading the whole thing.  **The caller should pass
            the first 1024 bytes.**  That is the number every plugin
            here is written against: none assumes more, and a plugin
            that needs to look further (``pe_host``, whose PE header
            can sit past a long DOS stub) re-opens ``source_path``
            itself.  Passing fewer than 1024 may make a plugin miss a
            file it could have handled; passing more is harmless.

        Returns
        -------
        bool
            ``True`` if this plugin should attempt extraction.
        """
        ...

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Extract zero or more GPUCodeBlobs from the source artifact.

        Parameters
        ----------
        source_path:
            Path to the input artifact.

        Yields
        ------
        GPUCodeBlob
            Each extracted blob of GPU machine code.
        """
        ...


# The protocol was called IngestPlugin before the package settled on "extract"
# as its verb. Kept as an alias so an out-of-tree plugin written against the
# old name still type-checks; it is not exported from the package root.
IngestPlugin = ExtractorPlugin
