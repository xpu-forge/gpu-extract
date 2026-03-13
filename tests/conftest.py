# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared pytest fixtures: synthetic container builders."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

# ELF e_machine constant for the AMDGPU architecture (see elf.h).
EM_AMDGPU = 224

# ---------------------------------------------------------------------------
# Minimal ELF / cubin construction helpers
# ---------------------------------------------------------------------------


def make_elf_header(
    ei_class: int = 2,
    ei_data: int = 1,
    e_machine: int = 190,
    e_flags: int = 0x50,
    e_shoff: int = 0,
    e_shentsize: int = 0,
    e_shnum: int = 0,
    e_shstrndx: int = 0,
) -> bytes:
    """Build a minimal 64-bit little-endian ELF header."""
    endian = "<" if ei_data == 1 else ">"

    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = ei_class
    e_ident[5] = ei_data
    e_ident[6] = 1  # EV_CURRENT
    e_ident[7] = 0  # ELFOSABI_NONE

    if ei_class == 2:
        hdr = struct.pack(
            f"{endian}HHIQQQIHHHHHH",
            2,
            e_machine,
            1,
            0,
            0,
            e_shoff,
            e_flags,
            64,
            0,
            0,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        )
    else:
        hdr = struct.pack(
            f"{endian}HHIIIIIHHHHHH",
            2,
            e_machine,
            1,
            0,
            0,
            e_shoff,
            e_flags,
            52,
            0,
            0,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        )
    return bytes(e_ident) + hdr


def make_cubin(
    sm_version: int = 80,
    kernel_names: list[str] | None = None,
) -> bytes:
    """Build a minimal cubin (CUDA ELF) with section headers and a symbol table.

    The output is parseable by :class:`CubinIngestPlugin`.
    """
    if kernel_names is None:
        kernel_names = ["saxpy"]

    endian = "<"

    # ---- string tables ----
    shstrtab_names = [".shstrtab", ".strtab", ".symtab"]
    for kn in kernel_names:
        shstrtab_names.append(f".text.{kn}")

    shstrtab_parts = [b"\x00"]
    shstr_off: dict[str, int] = {"": 0}
    pos = 1
    for name in shstrtab_names:
        encoded = name.encode("ascii") + b"\x00"
        shstr_off[name] = pos
        shstrtab_parts.append(encoded)
        pos += len(encoded)
    shstrtab_data = b"".join(shstrtab_parts)

    symstrtab_parts = [b"\x00"]
    symstr_off: dict[str, int] = {"": 0}
    spos = 1
    for kn in kernel_names:
        encoded = kn.encode("ascii") + b"\x00"
        symstr_off[kn] = spos
        symstrtab_parts.append(encoded)
        spos += len(encoded)
    symstrtab_data = b"".join(symstrtab_parts)

    text_data = b"\x00" * 128  # fake code

    # NULL symbol
    sym_null = struct.pack(f"{endian}IBBHQQ", 0, 0, 0, 0, 0, 0)
    sym_entries = sym_null
    # .text sections start at index 3 + <kernel_index>
    for idx, kn in enumerate(kernel_names):
        st_info = (1 << 4) | 2  # STB_GLOBAL | STT_FUNC
        shndx = 3 + idx  # .symtab is section 3, .text.X starts at 3+len(fixed)+idx
        # Correction: NULL=0, .shstrtab=1, .strtab=2, .symtab=3, .text.X=4+
        shndx = 4 + idx
        sym_entries += struct.pack(
            f"{endian}IBBHQQ",
            symstr_off[kn],
            st_info,
            0,
            shndx,
            0x1000,
            len(text_data),
        )
    symtab_data = sym_entries

    # ---- layout ----
    hdr_size = 64
    offset = hdr_size

    shstrtab_offset = offset
    offset += len(shstrtab_data)
    offset = (offset + 7) & ~7

    strtab_offset = offset
    offset += len(symstrtab_data)
    offset = (offset + 7) & ~7

    symtab_offset = offset
    offset += len(symtab_data)
    offset = (offset + 7) & ~7

    text_offset = offset
    offset += len(text_data)
    offset = (offset + 7) & ~7

    sh_offset = offset

    # Sections: NULL, .shstrtab, .strtab, .symtab, .text.kernel...
    num_sections = 4 + len(kernel_names)
    sh_entsize = 64

    def _shdr(
        sh_name,
        sh_type,
        sh_flags,
        sh_addr,
        sh_off,
        sh_size,
        sh_link=0,
        sh_info=0,
        sh_addralign=1,
        sh_entsize_=0,
    ):
        return struct.pack(
            f"{endian}IIQQQQIIQQ",
            sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_off,
            sh_size,
            sh_link,
            sh_info,
            sh_addralign,
            sh_entsize_,
        )

    shdrs = _shdr(0, 0, 0, 0, 0, 0)  # NULL
    shdrs += _shdr(shstr_off[".shstrtab"], 3, 0, 0, shstrtab_offset, len(shstrtab_data))
    shdrs += _shdr(shstr_off[".strtab"], 3, 0, 0, strtab_offset, len(symstrtab_data))
    shdrs += _shdr(
        shstr_off[".symtab"],
        2,
        0,
        0,
        symtab_offset,
        len(symtab_data),
        sh_link=2,
        sh_info=1,
        sh_addralign=8,
        sh_entsize_=24,
    )
    for kn in kernel_names:
        shdrs += _shdr(
            shstr_off[f".text.{kn}"],
            1,
            6,
            0x1000,
            text_offset,
            len(text_data),
            sh_addralign=16,
        )

    elf_hdr = make_elf_header(
        ei_class=2,
        ei_data=1,
        e_machine=190,
        e_flags=sm_version,
        e_shoff=sh_offset,
        e_shentsize=sh_entsize,
        e_shnum=num_sections,
        e_shstrndx=1,
    )

    total = sh_offset + len(shdrs)
    out = bytearray(total)
    out[0 : len(elf_hdr)] = elf_hdr
    out[shstrtab_offset : shstrtab_offset + len(shstrtab_data)] = shstrtab_data
    out[strtab_offset : strtab_offset + len(symstrtab_data)] = symstrtab_data
    out[symtab_offset : symtab_offset + len(symtab_data)] = symtab_data
    out[text_offset : text_offset + len(text_data)] = text_data
    out[sh_offset : sh_offset + len(shdrs)] = shdrs
    return bytes(out)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def saxpy_cubin_path() -> Path:
    """Path to the pre-generated saxpy_sm80.cubin test fixture."""
    p = Path(__file__).resolve().parents[1] / "fixtures" / "cubins" / "saxpy_sm80.cubin"
    if not p.exists():
        # Deliberately hard-fail rather than synthesising one. A generated
        # stand-in would let a test pass against a file that proves nothing,
        # and this path used to write into a tests/fixtures/ directory that
        # does not exist, shadowing the real corpus.
        pytest.fail(f"missing committed fixture: {p}")
    return p


@pytest.fixture
def cubin_bytes() -> bytes:
    """Raw bytes for a minimal sm_80 cubin with a saxpy kernel."""
    return make_cubin(sm_version=80, kernel_names=["saxpy"])


@pytest.fixture
def tmp_cubin(tmp_path: Path) -> Path:
    """Write a cubin to a temporary directory and return its path."""
    cubin_file = tmp_path / "saxpy_sm80.cubin"
    cubin_file.write_bytes(make_cubin(sm_version=80, kernel_names=["saxpy"]))
    return cubin_file


# ---------------------------------------------------------------------------
# AMD code object construction helpers
# ---------------------------------------------------------------------------


def make_amd_code_object(
    gfx_target_mach: int = 0x41,
    kernel_names: list[str] | None = None,
) -> bytes:
    """Build a minimal AMD GPU code object ELF (e_machine=224).

    The output is parseable by :class:`AmdOffloadIngestPlugin`.

    Parameters
    ----------
    gfx_target_mach:
        AMDGPU machine value to encode in e_flags.
        Default 0x41 -> gfx1100.
    kernel_names:
        List of kernel function names to include as FUNC symbols.
    """
    if kernel_names is None:
        kernel_names = ["saxpy"]

    endian = "<"

    # ---- string tables ----
    shstrtab_names = [".shstrtab", ".strtab", ".symtab", ".text"]
    shstrtab_parts = [b"\x00"]
    shstr_off: dict[str, int] = {"": 0}
    pos = 1
    for name in shstrtab_names:
        encoded = name.encode("ascii") + b"\x00"
        shstr_off[name] = pos
        shstrtab_parts.append(encoded)
        pos += len(encoded)
    shstrtab_data = b"".join(shstrtab_parts)

    symstrtab_parts = [b"\x00"]
    symstr_off: dict[str, int] = {"": 0}
    spos = 1
    for kn in kernel_names:
        encoded = kn.encode("ascii") + b"\x00"
        symstr_off[kn] = spos
        symstrtab_parts.append(encoded)
        spos += len(encoded)
    symstrtab_data = b"".join(symstrtab_parts)

    text_data = b"\x00" * 128  # fake code

    # Symbol table
    sym_null = struct.pack(f"{endian}IBBHQQ", 0, 0, 0, 0, 0, 0)
    sym_entries = sym_null
    for kn in kernel_names:
        st_info = (1 << 4) | 2  # STB_GLOBAL | STT_FUNC
        shndx = 4  # .text section index
        sym_entries += struct.pack(
            f"{endian}IBBHQQ",
            symstr_off[kn],
            st_info,
            0,
            shndx,
            0x1000,
            len(text_data),
        )
    symtab_data = sym_entries

    # ---- layout ----
    hdr_size = 64
    offset = hdr_size

    shstrtab_offset = offset
    offset += len(shstrtab_data)
    offset = (offset + 7) & ~7

    strtab_offset = offset
    offset += len(symstrtab_data)
    offset = (offset + 7) & ~7

    symtab_offset = offset
    offset += len(symtab_data)
    offset = (offset + 7) & ~7

    text_offset = offset
    offset += len(text_data)
    offset = (offset + 7) & ~7

    sh_offset = offset

    # Sections: NULL, .shstrtab, .strtab, .symtab, .text
    num_sections = 5
    sh_entsize = 64

    # ELF ident
    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = 2  # ELFCLASS64
    e_ident[5] = 1  # ELFDATA2LSB
    e_ident[6] = 1  # EV_CURRENT
    e_ident[7] = 64  # ELFOSABI_AMDGPU_HSA

    elf_hdr_rest = struct.pack(
        f"{endian}HHIQQQIHHHHHH",
        2,  # e_type: ET_EXEC
        EM_AMDGPU,  # e_machine
        1,  # e_version
        0,  # e_entry
        0,  # e_phoff
        sh_offset,  # e_shoff
        gfx_target_mach,  # e_flags (low byte = AMDGPU_MACH)
        64,  # e_ehsize
        0,  # e_phentsize
        0,  # e_phnum
        sh_entsize,  # e_shentsize
        num_sections,  # e_shnum
        1,  # e_shstrndx
    )

    elf_hdr = bytes(e_ident) + elf_hdr_rest

    def _shdr(
        sh_name,
        sh_type,
        sh_flags,
        sh_addr,
        sh_off,
        sh_size,
        sh_link=0,
        sh_info=0,
        sh_addralign=1,
        sh_entsize_=0,
    ):
        return struct.pack(
            f"{endian}IIQQQQIIQQ",
            sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_off,
            sh_size,
            sh_link,
            sh_info,
            sh_addralign,
            sh_entsize_,
        )

    shdrs = _shdr(0, 0, 0, 0, 0, 0)  # NULL
    shdrs += _shdr(shstr_off[".shstrtab"], 3, 0, 0, shstrtab_offset, len(shstrtab_data))
    shdrs += _shdr(shstr_off[".strtab"], 3, 0, 0, strtab_offset, len(symstrtab_data))
    shdrs += _shdr(
        shstr_off[".symtab"],
        2,
        0,
        0,
        symtab_offset,
        len(symtab_data),
        sh_link=2,
        sh_info=1,
        sh_addralign=8,
        sh_entsize_=24,
    )
    shdrs += _shdr(shstr_off[".text"], 1, 6, 0x1000, text_offset, len(text_data), sh_addralign=16)

    total = sh_offset + len(shdrs)
    out = bytearray(total)
    out[0 : len(elf_hdr)] = elf_hdr
    out[shstrtab_offset : shstrtab_offset + len(shstrtab_data)] = shstrtab_data
    out[strtab_offset : strtab_offset + len(symstrtab_data)] = symstrtab_data
    out[symtab_offset : symtab_offset + len(symtab_data)] = symtab_data
    out[text_offset : text_offset + len(text_data)] = text_data
    out[sh_offset : sh_offset + len(shdrs)] = shdrs
    return bytes(out)


@pytest.fixture
def saxpy_amd_co_path() -> Path:
    """Path to the pre-generated saxpy_gfx1100.co test fixture."""
    p = Path(__file__).resolve().parents[1] / "fixtures" / "code_objects" / "saxpy_gfx1100.co"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(make_amd_code_object(gfx_target_mach=0x41, kernel_names=["saxpy"]))
    return p


@pytest.fixture
def amd_co_bytes() -> bytes:
    """Raw bytes for a minimal gfx1100 AMD code object with a saxpy kernel."""
    return make_amd_code_object(gfx_target_mach=0x41, kernel_names=["saxpy"])


@pytest.fixture
def tmp_amd_co(tmp_path: Path) -> Path:
    """Write an AMD code object to a temporary directory and return its path."""
    co_file = tmp_path / "saxpy_gfx1100.co"
    co_file.write_bytes(make_amd_code_object(gfx_target_mach=0x41, kernel_names=["saxpy"]))
    return co_file
