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
    "MAX_ENTRIES_PER_CONTAINER",
    "OUTPUT_SIZE_FLOOR",
    "OUTPUT_SIZE_RATIO",
    "check_range",
    "conflicting_extents",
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
#
# The floor was 64 MiB, which meant the ratio could not bind below an 8 MiB
# input -- and no artifact comes close: the largest single output in an
# earlier, larger fixture set was 630,632 bytes, at a ratio of 1.0, and the
# largest fixture in the repo is 26,520 bytes.  A ceiling that no real input
# can approach is not a ceiling; every measured amplification bomb (3,530x out
# of 1.3 MiB, 20,000 payloads out of 480 KiB) sat far beneath it.
#
# 1 MiB keeps the floor above every observed absolute output with room to
# spare, and hands anything larger than 128 KiB straight to the 8x ratio --
# which is itself 8x the worst ratio ever measured.  A container is refused
# only when it asks for more than eight times its own size *and* more than a
# megabyte, which no artifact in that fixture set did.
OUTPUT_SIZE_FLOOR: Final = 1024 * 1024

# No real container in any supported format carries thousands of payloads.
# The cap exists so a parser cannot be walked into emitting one blob per byte.
MAX_BLOBS_PER_CONTAINER: Final = 4096

# How many directory entries a parser may *examine* in one container, as
# opposed to emit.  A container that describes 20,000 entries it will skip
# costs nothing per entry but is not a real artifact either, and a parser that
# keeps walking is a parser that can be kept busy.  65,536 is the ceiling an
# ELF section table can reach (``e_shnum`` is 16-bit), so it bounds the
# largest legitimate directory any format here carries.
MAX_ENTRIES_PER_CONTAINER: Final = 65536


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
        max_entries: int = MAX_ENTRIES_PER_CONTAINER,
        ratio: int = OUTPUT_SIZE_RATIO,
        floor: int = OUTPUT_SIZE_FLOOR,
    ) -> None:
        self.what = what
        self.input_size = input_size
        self.max_bytes = max(floor, input_size * ratio)
        self.max_blobs = max_blobs
        self.max_entries = max_entries
        self.emitted_bytes = 0
        self.emitted_blobs = 0
        self.walked_entries = 0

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

    def step(self) -> None:
        """Account for one directory entry *examined*; raise when over budget.

        :meth:`take` counts what a parser emits, which says nothing about a
        container that describes tens of thousands of entries it will skip.
        A parser walking a directory calls this once per entry, before it
        decides whether the entry is worth anything.
        """
        self.walked_entries += 1
        if self.walked_entries > self.max_entries:
            raise ExtractError(
                f"{self.what}: refusing to walk more than {self.max_entries} entries "
                f"in a {self.input_size}-byte input"
            )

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


def conflicting_extents(spans: list[tuple[int, int, int]]) -> set[int]:
    """Return the ids of the ``(start, end, id)`` extents that overlap another.

    :class:`DisjointRanges` is this package's record of "these bytes are
    already spoken for", and it is what does the detection. It names the pair
    but not which half is the intruder, and blaming whichever was claimed
    second is wrong exactly when it matters: a section that swallows its
    neighbours usually starts earliest and so claims first. Both sides are
    recorded instead, and every extent that overlaps anything is refused -- if
    two records claim the same bytes, neither can be shown to own them.

    Lives here rather than in a plugin because all three host formats need it.
    ELF, PE and Mach-O each describe their sections as an offset and a length
    the input chose, each was reading those two numbers as a slice, and a slice
    is forgiving in exactly the wrong way -- so each grew the same helper. Three
    copies of one rule is how the three drift apart, which is the defect the
    shared section-name table was created to fix one layer up.
    """
    layout = DisjointRanges()
    accepted: list[tuple[int, int, int]] = []
    conflicted: set[int] = set()
    for start, end, ident in sorted(spans):
        try:
            layout.claim(start, end - start, f"extent {ident}")
        except ExtractError:
            conflicted.add(ident)
            conflicted.update(i for other_start, other_end, i in accepted if other_start < end and start < other_end)
            continue
        accepted.append((start, end, ident))
    return conflicted
