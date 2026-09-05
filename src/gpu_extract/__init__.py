# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pull GPU machine code out of the containers it ships in.

A GPU kernel almost never arrives as a bare file. It is wrapped in a fatbin,
which is wrapped in a host ELF, PE or Mach-O, or buried in a model container
or a firmware image. This package's whole job is to get it out, and to say
where it came from.

It stops there deliberately. Nothing here disassembles, analyses or judges the
code it produces -- it hands back :class:`~gpu_extract.types.GPUCodeBlob` and
lets the caller decide what that is for.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from gpu_extract.base import ExtractorPlugin
from gpu_extract.exceptions import ExtractError, UnsupportedFormatError
from gpu_extract.types import GPUCodeBlob

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

__all__ = [
    "ExtractError",
    "ExtractorPlugin",
    "GPUCodeBlob",
    "UnsupportedFormatError",
    "__version__",
    "extract_blobs",
    "iter_plugins",
]

__version__ = "0.1.0"


def iter_plugins() -> list[ExtractorPlugin]:
    """Return an instance of every extractor registered on the entry point.

    Discovery is by entry point rather than by import, so a third party can
    add a container format without this package knowing about it.

    That openness cuts both ways: a plugin from outside this package can raise
    anything at all when it is imported or constructed, and one that did took
    discovery down with it -- every other extractor became invisible because
    one stranger's module failed. Each entry point is therefore loaded on its
    own, and a failure is reported and skipped.
    """

    from importlib.metadata import entry_points

    found: list[ExtractorPlugin] = []
    for ep in entry_points(group="gpu_extract.plugins"):
        try:
            found.append(ep.load()())
        except Exception as exc:  # third-party code: any failure is possible, and none of them is ours
            logger.warning(
                "gpu_extract: skipping plugin {!r} from {!r}: it failed to load ({}: {})",
                ep.name,
                ep.value,
                type(exc).__name__,
                exc,
            )
    return found


#: How many bytes of the file every plugin's ``detect()`` is written against.
#: A plugin that needs more re-opens ``source_path`` itself.
DETECT_HEAD_BYTES = 1024


def extract_blobs(
    path: "Path",
    *,
    head_bytes: int = DETECT_HEAD_BYTES,
    plugins: "list[ExtractorPlugin] | None" = None,
) -> "Iterator[GPUCodeBlob]":
    """Yield every GPU code blob in *path*, from whichever extractors claim it.

    This is the function most callers want. Rolling the loop by hand is easy to
    get wrong in ways that are quiet rather than loud: passing too small a head
    to ``detect()``, letting one bad container abort the sweep, or not noticing
    that more than one extractor claimed the file.

    An extractor that fails is reported and skipped, so a single malformed
    container in a directory does not stop the rest. Anything that is not an
    :class:`~gpu_extract.exceptions.ExtractError` is left to propagate -- it is
    a bug in the extractor rather than a property of the file, and swallowing
    it would hide exactly the defects worth knowing about.

    Yields nothing at all for a file no extractor recognises, and for one that
    is recognised but holds no device code. Those two cases are deliberately
    not distinguished here; use :func:`iter_plugins` and call ``detect()``
    yourself if the difference matters.
    """

    import stat as _stat
    from pathlib import Path as _Path

    path = _Path(path)

    # Only regular files. ``open("rb").read()`` on a FIFO blocks until someone
    # writes to it -- forever, in a directory sweep -- and on a directory or a
    # broken symlink it raises OSError, which is not an ExtractError and so
    # ended the caller's sweep instead of skipping the one bad entry. stat()
    # follows symlinks, so a symlink to a real file still works.
    try:
        st = path.stat()
    except OSError as exc:
        logger.warning("gpu_extract: cannot stat {}: {}", path, exc)
        return
    if not _stat.S_ISREG(st.st_mode):
        logger.debug("gpu_extract: {} is not a regular file; skipping", path)
        return

    # A ``with`` block, because the bare ``path.open(...).read(...)`` leaked a
    # descriptor per file: a sweep of a few thousand artifacts ran the process
    # out of file handles, and the failure landed on whichever unlucky file
    # came after the limit rather than on anything actually wrong.
    try:
        with path.open("rb") as fh:
            head = fh.read(head_bytes)
    except OSError as exc:
        logger.warning("gpu_extract: cannot read {}: {}", path, exc)
        return
    for plugin in iter_plugins() if plugins is None else plugins:
        try:
            claimed = plugin.detect(path, head)
        except Exception as exc:  # noqa: BLE001 -- a detector must never decide the sweep
            logger.warning("gpu_extract: {} detect() failed on {}: {}", plugin.name, path.name, exc)
            continue
        if not claimed:
            continue
        try:
            yield from plugin.extract(path)
        except ExtractError as exc:
            logger.warning("gpu_extract: {} could not read {}: {}", plugin.name, path.name, exc)
