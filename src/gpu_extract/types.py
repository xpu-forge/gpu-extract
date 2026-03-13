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

    ``extraction_path``
        Breadcrumbs from the input file down to these bytes. The first
        element is always the source file's name; the rest name each
        container that was opened on the way, in order. A cubin lifted
        out of a fatbin inside a host ELF reads
        ``["app.elf", ".nv_fatbin[0]", "entry_0_sm_80"]``; a file that was
        the blob itself reads just ``["kernel.cubin"]``.
    """

    blob_id: str  # sha256 of raw_bytes
    vendor: str
    target_arch: str  # sm_80, gfx1100, XeHPG, fuc5, vbios, "unknown", etc.
    container_format: str
    raw_bytes: bytes
    source_artifact: Path  # original input file
    extraction_path: list[str]
    extraction_method: str  # plugin that produced this; may carry a path suffix ("gsp_riscv.nested_elf")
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
            "container_metadata": self.container_metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GPUCodeBlob:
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
            container_metadata=data.get("container_metadata", {}),
        )
