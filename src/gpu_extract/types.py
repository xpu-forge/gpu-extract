# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The interchange type this package produces.

Everything here exists to describe one blob of GPU machine code and where it
came from. Deliberately narrow: this package's job ends once the code is out
of its container, so nothing about disassembly, symbols or analysis belongs in
this file.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["GPUCodeBlob"]


@dataclass
class GPUCodeBlob:
    """A single blob of GPU machine code extracted from a host artifact.

    The three string fields below are free-form by type, but the plugins
    shipped in this package only ever emit the values listed. Nothing
    validates them, and a third-party plugin may emit others.

    ``vendor``
        The silicon vendor, and nothing else: ``nvidia``, ``amd``, ``intel``,
        ``apple``, or ``unknown``.

        This deliberately does not name the engine. Falcon microcontrollers and
        the RISC-V GPU System Processor are both NVIDIA parts and both report
        ``nvidia``; they once reported ``falcon`` and ``nvidia_gsp``, which
        meant a consumer filtering on ``vendor == "nvidia"`` silently dropped
        every firmware blob. What kind of thing the bytes are belongs in
        ``container_format`` and ``target_arch``, which carry it.

        SPIR-V is vendor-neutral but is tagged ``intel``; see
        :mod:`gpu_extract.plugins.spirv` for why.

    ``container_format``
        What the bytes are and what they came out of: ``cubin``,
        ``fatbin_extracted``, ``amdgpu_co``, ``ze_binary``, ``spirv``,
        ``ptx_text``, ``macho_metallib``, ``trt_engine``, ``nvgi``,
        ``pci_option_rom``, ``libos_wrapper_elf``, ``riscv64_elf``,
        ``falcon_fuc_raw``, ``falcon_hs_container``,
        ``falcon_hs_encrypted``.

    ``target_arch``
        What the bytes are *for*. Three different kinds of value share this
        field, and a consumer that assumes only the first will be wrong about
        a third of what this package produces:

        * A real architecture -- ``sm_80``, ``gfx1100``, ``XeHPG``, ``fuc5``,
          ``riscv64-libos-kernel``. This is what the field is for.
        * A **format name standing in for an architecture**, where the bytes
          are portable, or are not GPU code at all, or the architecture is
          not recoverable: ``spirv`` (an IR, targeted at nothing in
          particular), ``vbios`` (a whole firmware image), and
          ``host_x86_oprom`` (an x86 option ROM, which is host code lifted out
          of a GPU firmware image).
        * ``"unknown"``, meaning the plugin looked and could not tell. Apple
          Metal shader code reads this because the AGX generation is not
          always recoverable; a zebin with no ``.note.intelgt.compat`` reads it
          because IGC wrote the target nowhere else. It is deliberately not a
          guess at a nearby generation.

    ``extraction_path``
        Breadcrumbs from the input file down to these bytes. The first element
        is always the source file's name; the rest name each container that was
        opened on the way, in order. A file that was the blob itself reads just
        ``["kernel.cubin"]``.

        **These strings are not a stable interface.** The package is 0.1.0 and
        the shapes below are what the plugins happen to emit today; several
        formats have arrived at different conventions for the same conceptual
        step, and reconciling them is a change worth making before 1.0. Match
        on ``extraction_method`` and ``container_format``, or read the
        structured fields in ``container_metadata``. Parsing these strings will
        break.

        What is emitted today, by the step being described:

        ==============================  ==================================================
        step                            forms in use
        ==============================  ==================================================
        a section of a host binary      ``.nv_fatbin`` (ELF), ``pe_section:.nv_fatb``
                                        (PE), ``macho_section:__nv_fatbin`` (Mach-O)
        one entry of a fatbin           ``entry_0_sm_80``
        one entry of a clang bundle     ``clang_bundle[1]:hipv4-amdgcn-amd-amdhsa--gfx900``
        one code object found by scan   ``co_0``
        one option ROM in a VBIOS       ``pci_oprom[1]@0x1e00``
        one nested ELF in GSP firmware  the nested image's own name
        ==============================  ==================================================

        So a cubin lifted out of a fatbin inside a Windows host binary reads
        ``["app.dll", "pe_section:.nv_fatb", "entry_0_sm_80"]``, and the same
        cubin inside a Linux one reads ``["app.elf", ".nv_fatbin",
        "entry_0_sm_80"]`` -- the same step, spelled two ways.

    ``extraction_method``
        The name of the plugin that produced this blob, and nothing else. It is
        exactly one of the entry-point names in ``gpu_extract.plugins``, so
        ``blob.extraction_method == plugin.name`` holds for every blob every
        plugin here emits, and ``tests/test_field_conventions.py`` enforces it.

        It once carried a dotted path suffix for plugins with more than one
        internal route (``gsp_riscv.nested_elf``). Nothing emits one now: seven
        plugins were putting something other than their own name here, which
        collapsed three different provenances to ``"fatbin"`` and made the
        field useless for the one question it answers. Which internal route
        produced the bytes moved to ``container_metadata["extraction_variant"]``
        -- ``nested_elf``, ``pci_oprom``, ``falcon_hs``, ``fatbin``,
        ``clang_bundle`` and so on.
    """

    blob_id: str  # sha256 of raw_bytes
    vendor: str
    target_arch: str  # an arch (sm_80, gfx1100), a format standing in for one (spirv), or "unknown"
    container_format: str
    raw_bytes: bytes
    source_artifact: Path  # original input file
    extraction_path: list[str]  # breadcrumbs; the string shapes are NOT stable, see above
    extraction_method: str  # the plugin that produced this, and only that
    container_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_bytes(cls, raw: bytes, **kwargs: Any) -> GPUCodeBlob:
        """Create a blob from raw bytes, computing the sha256 blob_id."""
        blob_id = hashlib.sha256(raw).hexdigest()
        return cls(blob_id=blob_id, raw_bytes=raw, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict. raw_bytes is base64-encoded."""
        return {
            "blob_id": self.blob_id,
            "vendor": self.vendor,
            "target_arch": self.target_arch,
            "container_format": self.container_format,
            "raw_bytes_b64": base64.b64encode(self.raw_bytes).decode("ascii"),
            "source_artifact": str(self.source_artifact),
            "extraction_path": list(self.extraction_path),
            "extraction_method": self.extraction_method,
            # Copied for the same reason ``extraction_path`` is: the caller
            # owns what it is handed. Returning the live dict let a consumer
            # that tagged the serialised form -- adding a run id, say -- mutate
            # the blob it came from. Shallow, matching the list above; a value
            # nested inside is still shared.
            "container_metadata": dict(self.container_metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GPUCodeBlob:
        """Rebuild a blob from :meth:`to_dict` output.

        This pair is the package's serialisation format, and the hardest thing
        here to change after 1.0 -- anything that persists a blob or sends it
        over a wire is holding these key names. ``tests/test_types.py``
        round-trips it.
        """
        raw = base64.b64decode(data["raw_bytes_b64"])
        return cls(
            blob_id=data["blob_id"],
            vendor=data["vendor"],
            target_arch=data["target_arch"],
            container_format=data["container_format"],
            raw_bytes=raw,
            source_artifact=Path(data["source_artifact"]),
            extraction_path=list(data["extraction_path"]),
            extraction_method=data["extraction_method"],
            # Likewise copied. Two blobs deserialised from one payload used to
            # share a metadata dict, so annotating either one changed both.
            container_metadata=dict(data.get("container_metadata", {})),
        )
