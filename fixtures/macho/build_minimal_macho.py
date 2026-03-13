# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate a minimal but valid Mach-O 64-bit fixture with an embedded fatbin.

The output is committed as ``minimal_with_fatbin.dylib`` and exercises
:mod:`gpu_extract.plugins.macho_host`.  Re-run this script only if the
embedded fatbin or Mach-O layout needs to change.

Not exercised in CI -- the committed binary is the cache.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent
FATBIN_SRC = FIXTURE_DIR.parent / "cubins" / "saxpy.fatbin"
OUTPUT = FIXTURE_DIR / "minimal_with_fatbin.dylib"

# Mach-O constants (from mach-o/loader.h).  Upper-case names mirror the C
# headers, so they live at module scope rather than inside the consuming
# function, where lint would read them as badly-named locals.
MH_MAGIC_64 = 0xFEEDFACF  # 64-bit Mach-O header, little-endian on disk
CPU_TYPE_X86_64 = 0x01000007
CPU_SUBTYPE_ALL = 3
MH_DYLIB = 6  # e_type: dylib image
MH_FLAG_NOUNDEFS = 0x1
LC_SEGMENT_64 = 0x19


def build() -> bytes:
    fatbin = FATBIN_SRC.read_bytes()

    # We'll emit one LC_SEGMENT_64 ("__NVIDIA") with one section ("__nv_fatbin").
    # Segment command layout:
    #   cmd, cmdsize, segname[16], vmaddr, vmsize, fileoff, filesize,
    #   maxprot, initprot, nsects, flags
    # Then one section record:
    #   sectname[16], segname[16], addr, size, offset, align, reloff, nreloc,
    #   flags, reserved1, reserved2, reserved3
    seg_cmd_fmt = "<II16sQQQQIIII"
    sec_fmt = "<16s16sQQIIIIIIII"
    header_fmt = "<IIIIIIII"  # magic, cpu_type, cpu_subtype, file_type, ncmds, sizeofcmds, flags, reserved

    header_size = struct.calcsize(header_fmt)
    seg_cmd_size = struct.calcsize(seg_cmd_fmt)
    sec_size = struct.calcsize(sec_fmt)
    cmdsize = seg_cmd_size + sec_size  # one segment + one section

    # Place raw section payload right after the header + load commands, 16-byte aligned.
    data_offset = header_size + cmdsize
    data_offset = (data_offset + 0xF) & ~0xF

    segname = b"__NVIDIA".ljust(16, b"\x00")
    sectname = b"__nv_fatbin".ljust(16, b"\x00")

    seg = struct.pack(
        seg_cmd_fmt,
        LC_SEGMENT_64,
        cmdsize,
        segname,
        0,  # vmaddr
        len(fatbin),  # vmsize
        data_offset,  # fileoff (unused when nsects>0 but fine)
        len(fatbin),  # filesize
        7,  # maxprot (rwx)
        7,  # initprot
        1,  # nsects
        0,  # flags
    )
    sec = struct.pack(
        sec_fmt,
        sectname,
        segname,
        0,  # addr
        len(fatbin),  # size
        data_offset,  # offset
        4,  # align (2^4)
        0,  # reloff
        0,  # nreloc
        0,  # flags
        0,
        0,
        0,  # reserved1/2/3
    )

    header = struct.pack(
        header_fmt,
        MH_MAGIC_64,
        CPU_TYPE_X86_64,
        CPU_SUBTYPE_ALL,
        MH_DYLIB,
        1,  # ncmds
        cmdsize,
        MH_FLAG_NOUNDEFS,
        0,  # reserved
    )

    body = header + seg + sec
    padding = b"\x00" * (data_offset - len(body))
    return body + padding + fatbin


def main() -> int:
    if not FATBIN_SRC.exists():
        print(f"Source fatbin missing: {FATBIN_SRC}", file=sys.stderr)
        return 1
    mo = build()
    OUTPUT.write_bytes(mo)
    print(f"wrote {OUTPUT}: {len(mo)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
