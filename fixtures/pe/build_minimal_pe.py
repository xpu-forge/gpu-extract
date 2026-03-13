# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate a minimal but valid PE64 fixture with an embedded fatbin.

The output is committed as ``minimal_with_fatbin.dll`` and is used by
:mod:`gpu_extract.plugins.pe_host` tests.  Re-run this script only if the
embedded fatbin or PE layout needs to change.

Not exercised in CI -- the committed binary is the cache.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent
FATBIN_SRC = FIXTURE_DIR.parent / "cubins" / "saxpy.fatbin"
OUTPUT = FIXTURE_DIR / "minimal_with_fatbin.dll"


def build() -> bytes:
    fatbin = FATBIN_SRC.read_bytes()

    # ------------------------------------------------------------------
    # DOS header + stub.  We only need MZ magic and e_lfanew pointing
    # at the PE signature; the rest of the DOS header is zeros.
    # ------------------------------------------------------------------
    dos_header = bytearray(64)
    dos_header[0:2] = b"MZ"
    # Put the PE signature right after the DOS header (offset 64).
    e_lfanew = 64
    dos_header[0x3C:0x40] = struct.pack("<I", e_lfanew)

    # ------------------------------------------------------------------
    # PE signature + COFF header + Optional header (PE32+) + 1 section.
    # ------------------------------------------------------------------
    pe_sig = b"PE\x00\x00"

    # COFF header
    machine_amd64 = 0x8664
    num_sections = 1
    time_date = 0
    ptr_sym = 0
    num_sym = 0
    size_opt = 0xF0  # PE32+ optional header length we emit below
    characteristics = 0x2022  # DLL, large address aware, executable image

    coff = struct.pack(
        "<HHIIIHH",
        machine_amd64,
        num_sections,
        time_date,
        ptr_sym,
        num_sym,
        size_opt,
        characteristics,
    )

    # Optional header PE32+ (magic 0x20B).  Most fields can be zero for
    # our purposes -- pefile just needs to parse them.
    opt_fixed = struct.pack(
        "<HBBIIIII",
        0x20B,  # magic (PE32+)
        14,
        0,  # linker version
        0,  # SizeOfCode
        0,  # SizeOfInitData
        0,  # SizeOfUninit
        0,  # AddressOfEntryPoint
        0,  # BaseOfCode
    )
    opt_ext = struct.pack(
        "<QIIHHHHHHIIIIHHQQQQII",
        0x10000000,  # ImageBase
        0x1000,  # SectionAlignment
        0x200,  # FileAlignment
        6,
        0,  # OS version
        0,
        0,  # Image version
        6,
        0,  # Subsystem version
        0,  # Win32Version (reserved)
        0x2000,  # SizeOfImage (arbitrary)
        0x200,  # SizeOfHeaders
        0,  # CheckSum
        2,  # Subsystem (GUI)
        0,  # DllCharacteristics
        0x100000,
        0x1000,  # Stack reserve/commit
        0x100000,
        0x1000,  # Heap reserve/commit
        0,  # LoaderFlags
        16,  # NumberOfRvaAndSizes
    )
    # 16 directory entries (RVA, size), all zero.
    data_dirs = b"\x00" * (16 * 8)

    optional = opt_fixed + opt_ext + data_dirs
    assert len(optional) == size_opt, f"optional header length {len(optional)} != {size_opt}"

    # ------------------------------------------------------------------
    # One section: .nv_fatbin holding the real fatbin bytes.  File
    # alignment is 0x200; raw data starts after the headers, rounded up.
    # ------------------------------------------------------------------
    headers_end = 64 + len(pe_sig) + len(coff) + size_opt + 40  # 40 = one section header
    raw_data_offset = ((headers_end + 0x1FF) // 0x200) * 0x200
    raw_data_size = ((len(fatbin) + 0x1FF) // 0x200) * 0x200  # align up

    section_name = b".nv_fatbin".ljust(8, b"\x00")
    virtual_size = len(fatbin)
    virtual_address = 0x1000
    section = struct.pack(
        "<8sIIIIIIHHI",
        section_name,
        virtual_size,
        virtual_address,
        raw_data_size,
        raw_data_offset,
        0,  # PointerToRelocations
        0,  # PointerToLinenumbers
        0,  # NumberOfRelocations
        0,  # NumberOfLinenumbers
        0x40000040,  # Characteristics: INITIALIZED_DATA | READ
    )
    assert len(section) == 40

    # ------------------------------------------------------------------
    # Assemble.
    # ------------------------------------------------------------------
    headers = bytes(dos_header) + pe_sig + coff + optional + section
    # Pad headers up to raw_data_offset with zeros.
    padding = b"\x00" * (raw_data_offset - len(headers))
    section_data = fatbin + b"\x00" * (raw_data_size - len(fatbin))
    return headers + padding + section_data


def main() -> int:
    if not FATBIN_SRC.exists():
        print(f"Source fatbin missing: {FATBIN_SRC}", file=sys.stderr)
        return 1
    pe_bytes = build()
    OUTPUT.write_bytes(pe_bytes)
    print(f"wrote {OUTPUT}: {len(pe_bytes)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
