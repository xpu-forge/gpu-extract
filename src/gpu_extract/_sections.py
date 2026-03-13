# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The section names host binaries use to carry GPU device code.

One logical set, three renderings. A toolchain emits the same conceptual
section into an ELF, a PE and a Mach-O, but each format mangles the name
differently: PE truncates to 8 characters, Mach-O to 16 and conventionally
prefixes with ``__``. Keeping three hand-maintained lists meant they drifted --
the ELF one was missing every non-NVIDIA family, so a ROCm host binary went
undetected by every plugin while its PE and Mach-O equivalents worked.

Derive the per-format names from one table instead, so adding a family adds it
everywhere.
"""

from __future__ import annotations

__all__ = ["CANONICAL_SECTIONS", "elf_names", "macho_names", "pe_names"]

#: Every section family known to carry device code, in its full ELF spelling.
CANONICAL_SECTIONS: tuple[str, ...] = (
    # NVIDIA CUDA
    ".nv_fatbin",
    ".nv.fatbin",
    ".nvFatBinSegment",
    "__nv_relfatbin",
    "__nvptx_device_offload",
    # AMD HIP / ROCm
    ".hip_fatbin",
    ".hipFatBinSegment",
    "__hip_fatbin",
    # Intel oneAPI / SYCL
    ".intel.gpu",
    "__intel_offload",
    ".sycl_offload",
    "__sycl_offload_entries",
    # OpenMP target offload, any vendor
    ".omp_offloading",
)

#: Mach-O also sees the clang offload bundle section directly.
_MACHO_EXTRA: tuple[str, ...] = ("__clang_offload",)

_PE_NAME_LEN = 8  # IMAGE_SECTION_HEADER.Name
_MACHO_NAME_LEN = 16  # struct section{,_64}.sectname


def elf_names() -> frozenset[str]:
    """Full names, as ELF stores them in ``.shstrtab``."""

    return frozenset(CANONICAL_SECTIONS)


def pe_names() -> frozenset[str]:
    """Full names plus their 8-character truncations.

    A PE section name field is 8 bytes with no terminator, so anything longer
    arrives cut short. Both forms are matched because a linker may emit either.
    """

    out = set(CANONICAL_SECTIONS)
    out |= {name[:_PE_NAME_LEN] for name in CANONICAL_SECTIONS if len(name) > _PE_NAME_LEN}
    return frozenset(out)


def macho_names() -> frozenset[str]:
    """Full names, ``__``-prefixed variants, and their 16-character truncations.

    Mach-O ``sectname`` is 16 bytes. ``__nvFatBinSegment`` (17) and
    ``__hipFatBinSegment`` (18) can therefore *never* appear in full, and
    listing only the full form matched nothing at all.
    """

    out = set(CANONICAL_SECTIONS) | set(_MACHO_EXTRA)
    for name in CANONICAL_SECTIONS:
        out.add("__" + name.lstrip("._") if not name.startswith("__") else name)
    out |= {name[:_MACHO_NAME_LEN] for name in list(out) if len(name) > _MACHO_NAME_LEN}
    return frozenset(out)
