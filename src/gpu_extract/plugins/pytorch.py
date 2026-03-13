# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ingest plugin for PyTorch model files (``.pt`` / ``.pth`` / ``.ckpt``).

Modern PyTorch checkpoints are ZIP archives containing a pickle file
(``archive/data.pkl``), a version file (``archive/version``), and the
tensor storages as binary files under ``archive/data/``. The older
unzipped format is a bare pickle stream. Both contain serialized
Python objects with tensor weights — *not* GPU machine code.

What's interesting here:

* **Pickle RCE surface.** Pickle streams can encode arbitrary
  callables (the ``R`` opcode = REDUCE = function call). A malicious
  checkpoint can execute arbitrary code on ``torch.load(...)``. This
  plugin decodes the stream with :func:`pickletools.genops` -- a pure
  decoder, it executes nothing -- and warns when an opcode that
  appears in RCE chains is genuinely *in the opcode stream*. What is
  reported is still a surface, not a verdict: a checkpoint can hold a
  legitimate ``GLOBAL``/``REDUCE`` pair. Following the operands to
  decide which callable is named is not implemented.
* **torch.compile cache references.** When a model was traced via
  ``torch.compile`` and the inductor cache was bundled into the
  checkpoint, the pickle stream may reference compiled CUDA kernels
  under ``data/__torch__/...``. Following those references to extract
  an embedded fatbin / cubin is not implemented yet.

The plugin is **detection-only** today: it recognizes the format, logs
the version and any suspicious-opcode warning, and yields zero
``GPUCodeBlob``s.
"""

from __future__ import annotations

# nosec B403 - pickletools is a *decoder*: genops walks the opcode stream and
# yields (opcode, arg, pos) triples without constructing an object, calling
# anything the stream names or importing any module it mentions. None of
# pickle's execution surface is reachable through it, and it is the only way
# to tell an opcode from the same byte inside a string constant.
import pickletools  # nosec B403
import zipfile
import zlib
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from gpu_extract.types import GPUCodeBlob

# Pickle opcodes that frequently appear in RCE chains, by the name
# ``pickletools`` gives them.
#
# These used to be matched as raw byte substrings over the whole ``data.pkl``.
# Four of them -- ``R``, ``i``, ``o``, ``c`` -- are ordinary ASCII letters, so
# the test fired on essentially every real checkpoint: any tensor named
# ``conv1`` or any payload byte 0x52 was a hit. A ``data.pkl`` of
# ``bytes(range(256))``, which is not a pickle stream at all, tripped the
# warning, while a genuinely benign minimal pickle tripped nothing -- the
# signal was inverted from what it claimed to be, which in a tool an analyst
# is meant to trust is worse than no signal.
#
# The stream is decoded properly now. ``pickletools.genops`` walks the opcode
# stream without building any object and without importing anything the
# pickle names, so it is safe to run on hostile input; a byte inside a string
# constant is an operand and is no longer mistaken for an opcode.
_SUSPICIOUS_PICKLE_OPCODES: frozenset[str] = frozenset(
    {
        "REDUCE",  # call a callable with an argument tuple
        "NEWOBJ",  # class instantiation via __new__
        "NEWOBJ_EX",
        "INST",  # old-style class instantiation
        "OBJ",  # alternate class instantiation
        "GLOBAL",  # load a name from a module (precondition to most RCE)
        "STACK_GLOBAL",  # newer alternative to GLOBAL
    }
)

# genops is pure Python, so a hostile 64 MiB "pickle" of one-byte opcodes is
# tens of millions of iterations. No real checkpoint's data.pkl comes close.
_MAX_PICKLE_OPS = 1_000_000

_ZIP_MAGIC = b"PK\x03\x04"

#: First byte of a pickle stream. 0x80 is PROTO (protocol 2 and up);
#: the rest are the opcodes a protocol-0/1 stream can legally open with.
_PICKLE_OPENERS: frozenset[bytes] = frozenset(
    {b"\x80", b"(", b"]", b"}", b"c", b"\x8a", b"K", b"M", b"J", b"S", b"V", b"X"}
)

# A checkpoint's pickle stream is metadata, not weights: real ones are
# kilobytes. Anything past this is not read -- a 4 MiB archive whose data.pkl
# expands to 4 GiB otherwise cost 4.1 GB of RSS and escaped as MemoryError.
_MAX_MEMBER_BYTES = 64 * 1024 * 1024
_MAX_MEMBERS = 4096
_CHUNK_BYTES = 1 << 20

# Everything ``zipfile`` is documented or observed to raise on a hostile
# archive. BadZipFile and OSError alone left NotImplementedError (unsupported
# compression method), zlib.error (corrupt deflate stream), LargeZipFile,
# EOFError, RuntimeError (encrypted entries) and ValueError free to escape.
_ZIP_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    zlib.error,
    NotImplementedError,
    RuntimeError,
    EOFError,
    ValueError,
    OSError,
    MemoryError,
)


class PyTorchIngestPlugin:
    """Ingest plugin for PyTorch ``.pt`` / ``.pth`` / ``.ckpt`` files."""

    name: str = "pytorch"
    supported_extensions: set[str] = {".pt", ".pth", ".ckpt"}
    supported_magic_bytes: list[bytes] = [_ZIP_MAGIC]

    def detect(self, source_path: Path, content_head: bytes) -> bool:
        if source_path.suffix.lower() not in self.supported_extensions:
            return False
        if not content_head.startswith(_ZIP_MAGIC):
            # Pre-1.6 bare-pickle format. There is no magic, but a pickle
            # stream starts with the protocol-2+ PROTO opcode (0x80) or one of
            # the protocol-0/1 opcodes -- claiming the file on its extension
            # alone meant any *.pt was reported as a checkpoint regardless of
            # content.
            return bool(content_head) and content_head[:1] in _PICKLE_OPENERS
        # Modern ZIP-based format. Cheap sanity check: the ZIP must
        # have at least one entry whose name ends with /data.pkl.
        # We can do a stricter check inside extract(); detect()
        # should stay fast.
        return True

    def extract(self, source_path: Path) -> Iterator[GPUCodeBlob]:
        """Parse the pickle stream; log version + RCE-surface
        warnings; yield zero blobs."""

        try:
            with zipfile.ZipFile(source_path) as zf:
                infos = zf.infolist()
                if len(infos) > _MAX_MEMBERS:
                    logger.warning(
                        "pytorch: {} declares {} members, past the {}-entry cap; " "reading the first {} only",
                        source_path.name,
                        len(infos),
                        _MAX_MEMBERS,
                        _MAX_MEMBERS,
                    )
                    infos = infos[:_MAX_MEMBERS]

                version = "<unknown>"
                version_infos = [i for i in infos if i.filename.endswith("version")]
                if version_infos:
                    version = self._read_capped(zf, version_infos[0], source_path).decode("utf-8", "replace").strip()

                pkl_infos = [i for i in infos if i.filename.endswith("data.pkl")]
                suspicious_opcodes: set[str] = set()
                pkl_bytes_total = 0
                for info in pkl_infos:
                    payload = self._read_capped(zf, info, source_path)
                    pkl_bytes_total += len(payload)
                    suspicious_opcodes |= self._scan_opcodes(payload, source_path, info.filename)
                logger.info(
                    "pytorch: {} (version={}, {} pickle stream(s), {} bytes)",
                    source_path.name,
                    version,
                    len(pkl_infos),
                    pkl_bytes_total,
                )
                if suspicious_opcodes:
                    logger.warning(
                        "pytorch: {} contains pickle opcodes commonly seen in "
                        "RCE chains ({}); torch.load() this file in a sandbox. "
                        "A later release will follow the operands to say which "
                        "callable is named.",
                        source_path.name,
                        ", ".join(sorted(suspicious_opcodes)),
                    )
        except zipfile.BadZipFile:
            logger.info(
                "pytorch: {} appears to be a pre-1.6 bare-pickle file (not a ZIP archive); detection-only, no parse",
                source_path.name,
            )
            return
        except _ZIP_ERRORS as exc:
            logger.warning(
                "pytorch: {} is not a readable ZIP archive ({}: {})",
                source_path,
                type(exc).__name__,
                exc,
            )
            return
        return
        yield  # pragma: no cover -- unreachable

    @staticmethod
    def _scan_opcodes(payload: bytes, source_path: Path, member: str) -> set[str]:
        """Return the RCE-relevant opcodes actually present in *payload*.

        ``pickletools.genops`` decodes the opcode stream and nothing more: it
        builds no objects, calls nothing the stream names, and imports no
        module it mentions, so it is safe on a hostile checkpoint. It is also
        the only way to tell an opcode byte from the same byte inside a string
        constant, which the byte-substring scan this replaces could not do.

        A truncated or malformed stream raises partway through; whatever was
        decoded before that point is still a true statement about the file, so
        it is kept and the failure is logged rather than swallowed.
        """
        if not payload:
            return set()
        found: set[str] = set()
        try:
            for n_ops, (opcode, _arg, _pos) in enumerate(pickletools.genops(payload), start=1):
                if opcode.name in _SUSPICIOUS_PICKLE_OPCODES:
                    found.add(opcode.name)
                if n_ops >= _MAX_PICKLE_OPS:
                    logger.warning(
                        "pytorch: {} member {!r} has more than {} pickle opcodes; stopping the scan there",
                        source_path.name,
                        member,
                        _MAX_PICKLE_OPS,
                    )
                    break
        except Exception as exc:  # genops decodes attacker bytes; any decoder error is possible
            logger.info(
                "pytorch: {} member {!r} is not a decodable pickle stream ({}: {}); "
                "reporting the {} opcode(s) decoded before that point",
                source_path.name,
                member,
                type(exc).__name__,
                exc,
                len(found),
            )
        return found

    @staticmethod
    def _read_capped(zf: zipfile.ZipFile, info: zipfile.ZipInfo, source_path: Path) -> bytes:
        """Read one archive member, never more than :data:`_MAX_MEMBER_BYTES`.

        The declared ``file_size`` is checked first so an oversized member is
        skipped without decompressing it, and the read itself is chunked and
        bounded besides -- a zip header is free to understate what the stream
        actually expands to, so the declared size cannot be the only guard.
        """
        if info.file_size > _MAX_MEMBER_BYTES:
            logger.warning(
                "pytorch: {} member {!r} declares {} bytes, past the {}-byte cap; skipping it",
                source_path.name,
                info.filename,
                info.file_size,
                _MAX_MEMBER_BYTES,
            )
            return b""
        out = bytearray()
        with zf.open(info) as fh:
            while len(out) < _MAX_MEMBER_BYTES:
                chunk = fh.read(min(_CHUNK_BYTES, _MAX_MEMBER_BYTES - len(out)))
                if not chunk:
                    break
                out.extend(chunk)
            else:
                logger.warning(
                    "pytorch: {} member {!r} expands past the {}-byte cap; truncating the scan",
                    source_path.name,
                    info.filename,
                    _MAX_MEMBER_BYTES,
                )
        return bytes(out)


__all__ = ["PyTorchIngestPlugin"]
