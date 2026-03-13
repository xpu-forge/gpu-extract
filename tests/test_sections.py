# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct tests for the one table of GPU section names.

``_sections.py`` exists because three hand-maintained lists drifted: the ELF
one was missing every non-NVIDIA family, so a ROCm host binary went undetected
by every plugin while its PE and Mach-O equivalents worked. The fix derives all
three renderings from one table.

Nothing imported ``CANONICAL_SECTIONS``, ``elf_names``, ``pe_names`` or
``macho_names`` from a test. The derivation rules -- PE truncates to 8
characters, Mach-O to 16 and conventionally prefixes with ``__`` -- were held
up only by downstream membership checks in the host plugins, and those pass a
name whether or not the truncation that name needs was ever generated. A rule
can be deleted and the plugin that depends on it still finds the one fixture it
is tested against.

The rules are asserted here, on the table itself.
"""

from __future__ import annotations

import pytest

from gpu_extract._sections import CANONICAL_SECTIONS, elf_names, macho_names, pe_names

_PE_NAME_LEN = 8  # IMAGE_SECTION_HEADER.Name
_MACHO_NAME_LEN = 16  # struct section{,_64}.sectname


# ---------------------------------------------------------------------------
# The table itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        # This is the drift that broke a real binary: only the NVIDIA block
        # existed in the ELF list.
        ("NVIDIA CUDA", (".nv_fatbin", ".nv.fatbin", ".nvFatBinSegment", "__nv_relfatbin")),
        ("AMD HIP / ROCm", (".hip_fatbin", ".hipFatBinSegment", "__hip_fatbin")),
        ("Intel oneAPI / SYCL", (".intel.gpu", "__intel_offload", ".sycl_offload", "__sycl_offload_entries")),
        ("OpenMP target offload", (".omp_offloading",)),
    ],
)
def test_every_vendor_family_is_in_the_canonical_table(family: str, expected: tuple[str, ...]) -> None:
    missing = [name for name in expected if name not in CANONICAL_SECTIONS]
    assert not missing, f"{family} names absent from CANONICAL_SECTIONS: {missing}"


def test_the_table_has_no_duplicates() -> None:
    """It is a tuple, so a duplicate is silent -- and means two families
    disagree about who owns a name."""

    assert len(CANONICAL_SECTIONS) == len(set(CANONICAL_SECTIONS))


# ---------------------------------------------------------------------------
# ELF: the names as the linker writes them
# ---------------------------------------------------------------------------


def test_elf_names_are_the_table_verbatim() -> None:
    """ELF stores full names in ``.shstrtab``; nothing is truncated or
    prefixed, so anything added or dropped here is a bug in the rendering."""

    assert elf_names() == frozenset(CANONICAL_SECTIONS)


# ---------------------------------------------------------------------------
# PE: 8-character truncation
# ---------------------------------------------------------------------------


def test_pe_names_include_every_full_name() -> None:
    """A linker may emit the full name when it fits, so both forms are needed."""

    assert set(CANONICAL_SECTIONS) <= pe_names()


@pytest.mark.parametrize(
    ("full", "truncated"),
    [
        (".nvFatBinSegment", ".nvFatBi"),
        (".hipFatBinSegment", ".hipFatB"),
        ("__nvptx_device_offload", "__nvptx_"),
        ("__sycl_offload_entries", "__sycl_o"),
        (".omp_offloading", ".omp_off"),
        (".nv_fatbin", ".nv_fatb"),
    ],
)
def test_pe_truncations_are_generated(full: str, truncated: str) -> None:
    """``IMAGE_SECTION_HEADER.Name`` is 8 bytes with no terminator, so a longer
    name arrives cut short and only the cut form will ever be matched."""

    assert full in CANONICAL_SECTIONS
    assert len(truncated) == _PE_NAME_LEN
    assert truncated in pe_names(), f"{full!r} has no 8-character form to match against"


def test_pe_truncation_is_applied_to_every_over_length_name() -> None:
    """Stated as the rule rather than as a list, so a name added to the table
    later cannot skip it."""

    missing = [name[:_PE_NAME_LEN] for name in CANONICAL_SECTIONS if len(name) > _PE_NAME_LEN]
    assert set(missing) <= pe_names()


def test_pe_names_adds_nothing_that_is_not_a_name_or_a_truncation_of_one() -> None:
    """The set must stay derived. An extra literal here is the hand-maintained
    list coming back."""

    allowed = set(CANONICAL_SECTIONS) | {name[:_PE_NAME_LEN] for name in CANONICAL_SECTIONS}
    assert pe_names() <= allowed


# ---------------------------------------------------------------------------
# Mach-O: __ prefixing and 16-character truncation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("elf_form", "macho_form"),
    [
        (".nv_fatbin", "__nv_fatbin"),
        (".hip_fatbin", "__hip_fatbin"),
        (".intel.gpu", "__intel.gpu"),
        (".omp_offloading", "__omp_offloading"),
        (".sycl_offload", "__sycl_offload"),
    ],
)
def test_macho_prefixes_the_dotted_names(elf_form: str, macho_form: str) -> None:
    """Mach-O convention is a ``__`` prefix in place of the leading ``.``."""

    assert elf_form in CANONICAL_SECTIONS
    assert macho_form in macho_names()


def test_macho_leaves_already_prefixed_names_alone() -> None:
    """``__hip_fatbin`` must not become ``____hip_fatbin``."""

    assert "__hip_fatbin" in macho_names()
    assert not any(name.startswith("____") for name in macho_names())


@pytest.mark.parametrize(
    ("full", "truncated"),
    [
        # 17 and 18 characters: these can *never* appear in full, so listing
        # only the full form matched nothing at all.
        ("__nvFatBinSegment", "__nvFatBinSegmen"),
        ("__hipFatBinSegment", "__hipFatBinSegme"),
        ("__nvptx_device_offload", "__nvptx_device_o"),
        ("__sycl_offload_entries", "__sycl_offload_e"),
    ],
)
def test_macho_truncations_are_generated(full: str, truncated: str) -> None:
    """``struct section{,_64}.sectname`` is 16 bytes."""

    assert len(full) > _MACHO_NAME_LEN
    assert len(truncated) == _MACHO_NAME_LEN
    assert truncated in macho_names(), f"{full!r} has no 16-character form to match against"


def test_macho_truncation_is_applied_to_every_over_length_name() -> None:
    """The rule, not a list -- including the ``__``-prefixed forms, which are
    two characters longer than what they were derived from and are therefore
    the ones most likely to overflow the field."""

    missing = {name[:_MACHO_NAME_LEN] for name in macho_names() if len(name) > _MACHO_NAME_LEN}
    assert missing <= macho_names()


def test_macho_sees_the_clang_offload_bundle_section() -> None:
    """Mach-O carries the bundle section directly, unlike ELF and PE."""

    assert "__clang_offload" in macho_names()


# ---------------------------------------------------------------------------
# The three renderings against each other
# ---------------------------------------------------------------------------


def test_no_rendering_is_missing_a_family_the_others_have() -> None:
    """The exact drift this module was written to stop.

    Every canonical name must be reachable in all three renderings -- in full
    where the field is wide enough, and otherwise as the truncation that field
    admits.
    """

    for name in CANONICAL_SECTIONS:
        assert name in elf_names(), f"{name} missing from the ELF rendering"
        assert name in pe_names() or name[:_PE_NAME_LEN] in pe_names(), f"{name} unmatchable in a PE"
        macho_candidates = {name, "__" + name.lstrip("._"), name[:_MACHO_NAME_LEN]}
        macho_candidates |= {("__" + name.lstrip("._"))[:_MACHO_NAME_LEN]}
        assert macho_candidates & macho_names(), f"{name} unmatchable in a Mach-O"
