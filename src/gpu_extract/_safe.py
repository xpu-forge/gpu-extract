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
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from typing import Any, Final

from gpu_extract.exceptions import ExtractError

__all__ = [
    "Budget",
    "DisjointRanges",
    "MAX_BLOBS_PER_ARTIFACT",
    "MAX_BLOBS_PER_CONTAINER",
    "MAX_ENTRIES_PER_CONTAINER",
    "MAX_OUTPUT_BYTES_ABSOLUTE",
    "input_cost_of",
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

# A container in any supported format is not expected to carry thousands of
# payloads.  The cap
# exists so a parser cannot be walked into emitting one blob per byte, and it
# stays tight because a crafted container is small.
MAX_BLOBS_PER_CONTAINER: Final = 4096

# The same bound for a whole *artifact*, which may hold many containers.
#
# These were one number, and it was the per-container one.  A host binary is
# not a container: it can hold many fatbin containers of a few cubins each,
# none near the per-container cap, and collapsing the two bounds truncated
# such a binary at exactly 4,096.  Nothing in the yielded
# stream said it had stopped early, so the result was a wrong answer wearing
# a complete one's clothes.
#
# 32,768 is eight times the per-container cap while staying far below
# one-blob-per-byte for any input worth walking.  Both bounds are enforced:
# the per-container cap still refuses a small crafted container outright.
MAX_BLOBS_PER_ARTIFACT: Final = 32768

# How many directory entries a parser may *examine* in one container, as
# opposed to emit.  A container that describes 20,000 entries it will skip
# costs nothing per entry but is not a real artifact either, and a parser that
# keeps walking is a parser that can be kept busy.  65,536 is the ceiling an
# ELF section table can reach (``e_shnum`` is 16-bit), so it bounds the
# largest legitimate directory any format here carries.
MAX_ENTRIES_PER_CONTAINER: Final = 65536

# Absolute ceiling on what one container may emit, used where the ratio cannot
# apply.
#
# The ratio above assumes output is carved *out of* the input, so output <=
# input.  Decompression breaks that assumption outright: a fatbin entry is a
# zstd frame, and a legitimate entry can expand by two orders of magnitude --
# exactly where a bomb would sit.  Raising the ratio to cover it would raise it for the
# carving parsers too, and disarm the check everywhere it does work.
#
# So the two are separated: a decompressing parser charges the *compressed*
# size against the ratio (which is still bounded by the input it read) and the
# decompressed size against this absolute ceiling.
#
# The ratio is charged against *whole-file* size, so it still does the real
# work even for the decompressing path; this ceiling is only a backstop for
# inputs so large that 8x of them is already unreasonable.
MAX_OUTPUT_BYTES_ABSOLUTE: Final = 4 * 1024 * 1024 * 1024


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
        max_output_bytes: int = MAX_OUTPUT_BYTES_ABSOLUTE,
    ) -> None:
        self.what = what
        self.input_size = input_size
        self.max_bytes = max(floor, input_size * ratio)
        self.max_blobs = max_blobs
        self.max_entries = max_entries
        self.max_output_bytes = max_output_bytes
        self.emitted_bytes = 0
        self.consumed_bytes = 0
        self.emitted_blobs = 0
        self.walked_entries = 0

    def take(self, n_bytes: int, *, input_cost: int | None = None) -> None:
        """Account for one blob of *n_bytes*; raise when over budget.

        *input_cost* is how many bytes of the *input* this blob consumed.  It
        defaults to *n_bytes*, which is right for every parser that carves a
        blob out of its input.  A parser that decompresses passes the
        compressed size instead: the ratio ceiling then still bounds how much
        of the input may be turned into output, while the expansion itself is
        bounded by :data:`MAX_OUTPUT_BYTES_ABSOLUTE`.  See the note there for
        why the ratio alone cannot do both jobs.
        """
        cost = n_bytes if input_cost is None else input_cost
        if self.emitted_blobs + 1 > self.max_blobs:
            raise ExtractError(
                f"{self.what}: refusing to emit more than {self.max_blobs} blobs "
                f"from a {self.input_size}-byte input"
            )
        if self.consumed_bytes + cost > self.max_bytes:
            # "consumed", not "emitted": once a parser decompresses, the two
            # stop being the same number, and this ceiling governs the former.
            # Saying "emitted" here printed the input tally under an output
            # label, which is the kind of message that sends someone looking in
            # the wrong place.
            raise ExtractError(
                f"{self.what}: would consume {self.consumed_bytes + cost} bytes of input "
                f"to produce output, over the {self.max_bytes}-byte ceiling for a "
                f"{self.input_size}-byte input"
            )
        if self.emitted_bytes + n_bytes > self.max_output_bytes:
            raise ExtractError(
                f"{self.what}: emitted output would reach "
                f"{self.emitted_bytes + n_bytes} bytes, over the absolute "
                f"{self.max_output_bytes}-byte ceiling"
            )
        self.emitted_bytes += n_bytes
        self.consumed_bytes += cost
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

    def would_exceed(self, n_bytes: int, *, input_cost: int | None = None) -> bool:
        """Return whether taking *n_bytes* would breach the budget.

        Mirrors :meth:`take` exactly, including the *input_cost* split, so a
        caller that checks before emitting gets the same answer taking would.
        """
        cost = n_bytes if input_cost is None else input_cost
        return (
            self.emitted_blobs + 1 > self.max_blobs
            or self.consumed_bytes + cost > self.max_bytes
            or self.emitted_bytes + n_bytes > self.max_output_bytes
        )


def input_cost_of(container_metadata: Mapping[str, Any], emitted_bytes: int) -> int:
    """How many *input* bytes a blob consumed, for :meth:`Budget.take`.

    A blob that was decompressed on the way out is larger than the bytes it
    was read from, and charging the inflated size against a ratio derived from
    the input can reject a legitimate artifact whose entries compress well,
    losing cubins to the 8x ceiling.

    Host plugins (ELF/PE/Mach-O) re-charge blobs produced by a nested parser
    against their own budget, so the compressed size has to travel with the
    blob rather than stopping at the parser that inflated it.  It travels in
    ``container_metadata``; this reads it back, and falls back to the emitted
    size for every blob that was carved rather than inflated.
    """
    if not container_metadata.get("fatbin_compressed"):
        return emitted_bytes
    payload = container_metadata.get("fatbin_payload_size")
    if not isinstance(payload, int) or payload <= 0:
        return emitted_bytes
    # Never charge *more* than the blob itself: a mis-declared payload size
    # must not be able to inflate the cost and squeeze out later entries.
    return min(payload, emitted_bytes)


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
    # ``accepted`` is built in ascending-start order and its members are
    # pairwise disjoint (that is what being accepted means), so it is sorted by
    # end as well.  That is what makes the bisect below exact: the extents
    # overlapping a given span are a *contiguous run*, not a scattered subset.
    accepted_ends: list[int] = []
    conflicted: set[int] = set()
    for start, end, ident in sorted(spans):
        try:
            layout.claim(start, end - start, f"extent {ident}")
        except ExtractError:
            conflicted.add(ident)
            # Naming the other half used to rescan every extent accepted so
            # far, once per conflict.  A section table may hold 65,535 entries
            # (``e_shnum`` is 16-bit), and a crafted one where each entry
            # shadows its neighbour made that quadratic: ~13s of pure CPU
            # inside what is meant to be a cheap validity check.
            first = bisect_right(accepted_ends, start)
            for other_start, _other_end, other_id in accepted[first:]:
                if other_start >= end:
                    break
                conflicted.add(other_id)
            continue
        accepted.append((start, end, ident))
        accepted_ends.append(end)
    return conflicted
