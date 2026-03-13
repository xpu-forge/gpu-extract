# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounds-checked reads and output budgeting for hostile container parsers.

Every parser in this package reads offsets and lengths that came out of the
file it is parsing.  Left unchecked those fields let a crafted input walk off
the end of a buffer (``struct.error``, ``IndexError``), spin for minutes, or
name a length that turns a few hundred kilobytes of input into gigabytes of
output.  This module is the one place that discipline lives, so a fix here
applies to every format at once.

Two things are on offer:

``u8`` / ``u16`` / ``u32`` / ``u64`` / :func:`read_slice`
    Fixed-width integer and slice reads that validate the range *before*
    touching the buffer and raise :class:`~gpu_extract.exceptions.ExtractError`
    when it does not fit.  They never clamp silently -- a parser that wants a
    short read must ask for one.

:class:`Budget` and :class:`DisjointRanges`
    Accounting for what a parser is about to emit.  A container may legally
    describe more bytes than it contains (regions can nest, and a summary blob
    can repeat its own input), so the ceiling is a multiple of the input size
    rather than the input size itself.  :class:`DisjointRanges` enforces the
    other half of the rule: two payloads carved out of one container must not
    claim the same bytes.
"""

from __future__ import annotations

import struct
from bisect import bisect_left
from typing import Any, Final

from gpu_extract.exceptions import ExtractError

__all__ = [
    "Budget",
    "DisjointRanges",
    "MAX_BLOBS_PER_CONTAINER",
    "OUTPUT_SIZE_FLOOR",
    "OUTPUT_SIZE_RATIO",
    "check_range",
    "read_slice",
    "u8",
    "u16",
    "u32",
    "u64",
    "unpack_at",
]

# Output ceiling for one container.  The largest ratio in an earlier, larger
# fixture set was 1.0 (a plugin that emits its whole input as a single blob); the
# formats that legitimately exceed 1.0 are the ones that emit a summary blob
# covering the whole input *and* the regions inside it, which lands near 2.0.
# 8x leaves an order of magnitude of headroom over anything observed while
# still cutting the measured amplification bombs (3,500x, 8,000x) off early.
OUTPUT_SIZE_RATIO: Final = 8

# Small inputs need an absolute floor or the ratio alone would reject a
# legitimately expansive parse of a few-kilobyte container.
OUTPUT_SIZE_FLOOR: Final = 64 * 1024 * 1024

# No real container in any supported format carries thousands of payloads.
# The cap exists so a parser cannot be walked into emitting one blob per byte.
MAX_BLOBS_PER_CONTAINER: Final = 4096


# ---------------------------------------------------------------------------
# Bounds-checked reads
# ---------------------------------------------------------------------------


def check_range(data: bytes, offset: int, size: int, what: str) -> None:
    """Raise :class:`ExtractError` unless ``data[offset:offset + size]`` is whole.

    Negative values are rejected too: a negative offset would silently index
    from the end of the buffer, which is never what a file format meant.
    """
    if offset < 0 or size < 0:
        raise ExtractError(f"{what}: negative offset/size ({offset}, {size})")
    if offset + size > len(data):
        raise ExtractError(f"{what}: range [{offset}, {offset + size}) runs past the end of a {len(data)}-byte buffer")


def read_slice(data: bytes, offset: int, size: int, what: str = "slice") -> bytes:
    """Return ``data[offset:offset + size]``, or raise if it does not fit."""
    check_range(data, offset, size, what)
    return data[offset : offset + size]


def unpack_at(data: bytes, offset: int, fmt: str, what: str = "field") -> tuple[Any, ...]:
    """Unpack *fmt* at *offset* after checking the whole struct is present.

    ``struct.unpack_from`` raises ``struct.error`` for a short buffer, which is
    exactly the exception this package must not leak.

    The element type follows *fmt*, so the tuple is ``Any``-typed: ``s`` fields
    yield ``bytes``, the integer codes yield ``int``.  Callers reading a single
    integer should prefer :func:`u16` / :func:`u32` / :func:`u64`, which are
    typed.
    """
    size = struct.calcsize(fmt)
    check_range(data, offset, size, what)
    return struct.unpack_from(fmt, data, offset)


def u8(data: bytes, offset: int, what: str = "u8") -> int:
    check_range(data, offset, 1, what)
    return data[offset]


def u16(data: bytes, offset: int, endian: str = "<", what: str = "u16") -> int:
    return int(unpack_at(data, offset, f"{endian}H", what)[0])


def u32(data: bytes, offset: int, endian: str = "<", what: str = "u32") -> int:
    return int(unpack_at(data, offset, f"{endian}I", what)[0])


def u64(data: bytes, offset: int, endian: str = "<", what: str = "u64") -> int:
    return int(unpack_at(data, offset, f"{endian}Q", what)[0])


# ---------------------------------------------------------------------------
# Output budgeting
# ---------------------------------------------------------------------------


class Budget:
    """Cap what one container may emit, relative to how big it is.

    A parser calls :meth:`take` immediately before yielding each blob.  When
    the running total would exceed the ceiling the call raises
    :class:`ExtractError` naming both the limit and the input it was derived
    from, so an operator can tell a genuine oversized artifact from an attack.
    """

    def __init__(
        self,
        input_size: int,
        *,
        what: str = "container",
        max_blobs: int = MAX_BLOBS_PER_CONTAINER,
        ratio: int = OUTPUT_SIZE_RATIO,
        floor: int = OUTPUT_SIZE_FLOOR,
    ) -> None:
        self.what = what
        self.input_size = input_size
        self.max_bytes = max(floor, input_size * ratio)
        self.max_blobs = max_blobs
        self.emitted_bytes = 0
        self.emitted_blobs = 0

    def take(self, n_bytes: int) -> None:
        """Account for one blob of *n_bytes*; raise when over budget."""
        if self.emitted_blobs + 1 > self.max_blobs:
            raise ExtractError(
                f"{self.what}: refusing to emit more than {self.max_blobs} blobs "
                f"from a {self.input_size}-byte input"
            )
        if self.emitted_bytes + n_bytes > self.max_bytes:
            raise ExtractError(
                f"{self.what}: emitted output would reach "
                f"{self.emitted_bytes + n_bytes} bytes, over the {self.max_bytes}-byte "
                f"ceiling for a {self.input_size}-byte input"
            )
        self.emitted_bytes += n_bytes
        self.emitted_blobs += 1

    def would_exceed(self, n_bytes: int) -> bool:
        """Return whether taking *n_bytes* would breach the budget."""
        return self.emitted_blobs + 1 > self.max_blobs or self.emitted_bytes + n_bytes > self.max_bytes


class DisjointRanges:
    """Record claimed ``[start, start + length)`` regions and reject overlap.

    Payloads carved out of one container describe distinct regions of it.  A
    crafted file that points every entry at the same bytes is how a quarter of
    a megabyte turns into two gigabytes, so overlap is treated as malformed
    rather than merely wasteful.
    """

    def __init__(self) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []

    def claim(self, start: int, length: int, what: str = "region") -> None:
        """Record a region, raising :class:`ExtractError` if it overlaps one already held."""
        if start < 0 or length < 0:
            raise ExtractError(f"{what}: negative region ({start}, {length})")
        end = start + length
        idx = bisect_left(self._starts, start)
        # The neighbour on either side is the only one that can overlap, since
        # everything already recorded is disjoint and kept in order.
        if idx > 0 and self._ends[idx - 1] > start:
            raise ExtractError(
                f"{what}: region [{start}, {end}) overlaps [{self._starts[idx - 1]}, {self._ends[idx - 1]})"
            )
        if idx < len(self._starts) and end > self._starts[idx]:
            raise ExtractError(f"{what}: region [{start}, {end}) overlaps [{self._starts[idx]}, {self._ends[idx]})")
        self._starts.insert(idx, start)
        self._ends.insert(idx, end)

    def __len__(self) -> int:
        return len(self._starts)
