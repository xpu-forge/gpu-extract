# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the ML-framework ingest plugins.

Safetensors, PyTorch, ONNX and TFLite are detection-only — they
recognize the format and log metadata (plus, for PyTorch, a pickle
opcode warning), but yield zero ``GPUCodeBlob``s, because these
formats carry weights rather than GPU code. TensorRT yields exactly
one blob holding the whole engine file, unparsed.

Every fixture below is synthesised in-process. There are no committed
fixtures for these formats: real engines need libnvinfer, and the TRT
format is proprietary enough that a hand-built header only exercises
the scanner rather than proving it right about a real file.
"""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path

import pytest

from gpu_extract.plugins.onnx import OnnxIngestPlugin
from gpu_extract.plugins.pytorch import PyTorchIngestPlugin
from gpu_extract.plugins.safetensors import SafetensorsIngestPlugin
from gpu_extract.plugins.tensorrt import TensorRTIngestPlugin
from gpu_extract.plugins.tflite import TfliteIngestPlugin
from tests.conftest import logs_from

# ---------------------------------------------------------------------------
# Helpers — build minimal valid fixtures so the tests don't depend on
# real torch / safetensors packages being installed.
# ---------------------------------------------------------------------------


def _make_safetensors(path: Path, *, framework: str = "pt", tensor_count: int = 1) -> Path:
    header = {"__metadata__": {"format": framework}}
    for i in range(tensor_count):
        header[f"tensor_{i}"] = {
            "dtype": "F32",
            "shape": [1, 1],
            "data_offsets": [i * 4, (i + 1) * 4],
        }
    header_bytes = json.dumps(header).encode("utf-8")
    data_bytes = b"\x00\x00\x80\x3f" * tensor_count  # 1.0 floats
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + data_bytes)
    return path


def _make_pytorch(path: Path, *, suspicious: bool = False) -> Path:
    if suspicious:
        # Includes GLOBAL ('c') + REDUCE ('R') — RCE chain canary.
        pickle_bytes = b"\x80\x04cos\nsystem\n\x8c\x02ls\x85\x94R\x94."
    else:
        # Pure data — empty dict + string key + int value.
        pickle_bytes = b"\x80\x04}\x94\x8c\x05state\x94K\x00s."
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/data.pkl", pickle_bytes)
    path.write_bytes(buf.getvalue())
    return path


# ---------------------------------------------------------------------------
# safetensors
# ---------------------------------------------------------------------------


def test_safetensors_detect_by_extension(tmp_path: Path) -> None:
    p = _make_safetensors(tmp_path / "model.safetensors")
    plugin = SafetensorsIngestPlugin()
    head = p.read_bytes()[:1024]
    assert plugin.detect(p, head) is True


def test_safetensors_detect_without_extension(tmp_path: Path) -> None:
    """Structural detection: sane header length + ``{`` at byte 8."""
    p = _make_safetensors(tmp_path / "model.bin")  # wrong extension
    plugin = SafetensorsIngestPlugin()
    head = p.read_bytes()[:1024]
    assert plugin.detect(p, head) is True


def test_safetensors_reject_random_bytes(tmp_path: Path) -> None:
    p = tmp_path / "junk.safetensors"
    p.write_bytes(b"\xff" * 100)  # nonsense header length
    plugin = SafetensorsIngestPlugin()
    head = p.read_bytes()[:1024]
    assert plugin.detect(p, head) is False


def test_safetensors_extract_yields_zero_blobs(tmp_path: Path) -> None:
    """safetensors files have no GPU code — extract yields zero blobs.

    ``blobs == []`` on its own proves nothing here: this plugin constructs no
    blobs on any path, so the assertion holds whether or not the header was
    read. The parse is only observable in what it logged, so that is asserted
    too -- deleting the header parse fails this test.
    """
    p = _make_safetensors(tmp_path / "model.safetensors", tensor_count=3)
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(SafetensorsIngestPlugin().extract(p)))

    assert blobs == []
    assert "3 tensors" in logged, logged


def test_safetensors_logs_framework_and_count(tmp_path: Path) -> None:
    """The log line is this plugin's entire output, so it is the assertion.

    This test used to have no assertion at all, and took a ``caplog`` it never
    read -- loguru does not go through ``logging``, so ``caplog`` would have
    been empty anyway. It passed with the plugin's body deleted.
    """
    p = _make_safetensors(tmp_path / "model.safetensors", framework="tf", tensor_count=5)
    logged = logs_from(lambda: list(SafetensorsIngestPlugin().extract(p)))

    assert "framework=tf" in logged, logged
    assert "5 tensors" in logged, logged


def test_safetensors_handles_truncated_header(tmp_path: Path) -> None:
    """A header shorter than it claims is reported, not silently ignored."""
    p = tmp_path / "broken.safetensors"
    # Header claims 1000 bytes but file ends after 100
    p.write_bytes(struct.pack("<Q", 1000) + b"{" * 90)
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(SafetensorsIngestPlugin().extract(p)))

    assert blobs == []
    assert "truncated" in logged, logged
    assert "expected 1000 bytes, got 90" in logged, logged


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


def test_pytorch_detect_pt_extension(tmp_path: Path) -> None:
    p = _make_pytorch(tmp_path / "model.pt")
    plugin = PyTorchIngestPlugin()
    head = p.read_bytes()[:1024]
    assert plugin.detect(p, head) is True


def test_pytorch_detect_pth_and_ckpt(tmp_path: Path) -> None:
    plugin = PyTorchIngestPlugin()
    for ext in (".pth", ".ckpt"):
        p = _make_pytorch(tmp_path / f"model{ext}")
        head = p.read_bytes()[:1024]
        assert plugin.detect(p, head) is True, f"failed for {ext}"


def test_pytorch_rejects_other_extensions(tmp_path: Path) -> None:
    p = tmp_path / "looks_like_zip.zip"
    p.write_bytes(b"PK\x03\x04" + b"\x00" * 100)
    plugin = PyTorchIngestPlugin()
    head = p.read_bytes()[:1024]
    assert plugin.detect(p, head) is False


def test_pytorch_extract_clean_yields_zero_blobs(tmp_path: Path) -> None:
    """A benign checkpoint: the archive is read, and nothing is warned about."""
    p = _make_pytorch(tmp_path / "clean.pt", suspicious=False)
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(PyTorchIngestPlugin().extract(p)))

    assert blobs == []
    assert "version=3" in logged, logged
    assert "1 pickle stream(s)" in logged, logged
    assert "RCE chains" not in logged, logged


def test_pytorch_extract_suspicious_yields_zero_blobs(tmp_path: Path) -> None:
    """Suspicious checkpoint: still zero blobs, and the warning names the opcodes.

    Without the log assertion this is identical to the benign case above --
    both said only ``== []``, which is what this plugin returns on every input,
    so nothing distinguished a checkpoint that decodes an RCE chain from one
    that does not.
    """
    p = _make_pytorch(tmp_path / "suspicious.pt", suspicious=True)
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(PyTorchIngestPlugin().extract(p)))

    assert blobs == []
    assert "RCE chains" in logged, logged
    assert "GLOBAL" in logged and "REDUCE" in logged, logged


def test_pytorch_handles_pre_1_6_bare_pickle(tmp_path: Path) -> None:
    """Pre-1.6 PyTorch checkpoints are bare pickle, not ZIP."""
    p = tmp_path / "ancient.pt"
    p.write_bytes(b"\x80\x02}q\x00.")  # minimal pickle stream
    plugin = PyTorchIngestPlugin()
    head = p.read_bytes()[:1024]
    assert plugin.detect(p, head) is True  # extension match

    blobs: list = []
    logged = logs_from(lambda: blobs.extend(plugin.extract(p)))
    assert blobs == []  # bare-pickle path: detection-only, no parse
    assert "pre-1.6 bare-pickle" in logged, logged


# ---------------------------------------------------------------------------
# Cross-plugin checks
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# TensorRT engine ingest
# ---------------------------------------------------------------------------


def _make_trt_engine(
    path: Path,
    *,
    magic: bytes = b"ftrt",
    trt_version: str = "8.6.1.6",
    sm_targets: tuple[str, ...] = ("sm_75", "sm_86"),
    cuda_version: str = "12.1",
    platform: str = "Linux",
) -> Path:
    """Build a synthetic TRT engine header for testing.

    Real TRT engines are produced by libnvinfer (closed-source); we
    fake just enough of the header for the plugin's heuristic scanner
    to recover. The bytes are not a valid TRT engine — they only need
    to exercise the parser without crashing.
    """
    blob = bytearray()
    blob += magic
    blob += b"\x00" * 16
    blob += b"TensorRT " + trt_version.encode("ascii") + b"\x00"
    blob += platform.encode("ascii") + b"\x00"
    blob += b"CUDA " + cuda_version.encode("ascii") + b"\x00"
    for sm in sm_targets:
        blob += sm.encode("ascii") + b"\x00"
    blob += b"\x00" * 512  # padding
    path.write_bytes(bytes(blob))
    return path


def test_tensorrt_detect_engine_extension(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.engine")
    plugin = TensorRTIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_tensorrt_detect_plan_extension(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.plan")
    plugin = TensorRTIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_tensorrt_detect_trt_extension(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.trt")
    plugin = TensorRTIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_tensorrt_detect_without_extension_via_magic(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.bin")
    plugin = TensorRTIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_tensorrt_rejects_random_bytes(tmp_path: Path) -> None:
    p = tmp_path / "junk.bin"
    p.write_bytes(b"\x00" * 256)
    plugin = TensorRTIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is False


# An engine begins with its magic. The extension used to be sufficient on its
# own, and the magic test was a substring search over the first kilobyte --
# between them any file named ``*.plan`` and any extensionless file with
# ``de ad be ef`` near its start was claimed, and returned whole as a
# ``trt_engine`` blob. These are the cases neither of those could decline.


@pytest.mark.parametrize(
    ("what", "name", "body"),
    [
        (
            "plain text under a .plan name",
            "notes.plan",
            b"Deployment plan for the inference service.\nStep 1: build the engine.\n" * 20,
        ),
        (
            "a YAML config under a .engine name",
            "config.engine",
            b"engine:\n  precision: fp16\n  workspace_mb: 4096\n" * 40,
        ),
        (
            "the DEADBEEF sentinel 16 bytes in, not at 0",
            "late_magic.bin",
            b"\x00" * 16 + b"\xef\xbe\xad\xde" + b"\x00" * 512,
        ),
        (
            "the magic in the middle of a text file",
            "mention.trt",
            b"the older sentinel is " + b"\xef\xbe\xad\xde" + b" at offset 22\n" * 20,
        ),
        ("an ELF that happens to be named .plan", "kernel.plan", b"\x7fELF" + b"\x00" * 512),
    ],
)
def test_tensorrt_declines_what_does_not_begin_with_the_magic(
    tmp_path: Path, what: str, name: str, body: bytes
) -> None:
    path = tmp_path / name
    path.write_bytes(body)
    assert TensorRTIngestPlugin().detect(path, path.read_bytes()[:1024]) is False, what


@pytest.mark.parametrize("name", ["notes.plan", "late_magic.bin"])
def test_no_trt_engine_blob_reaches_the_public_api_from_those(tmp_path: Path, name: str) -> None:
    """``detect()`` is only half of it; what mattered was the fabricated blob."""
    import gpu_extract

    path = tmp_path / name
    path.write_bytes(b"\x00" * 16 + b"\xef\xbe\xad\xde" + b"a plan, not an engine\n" * 30)
    assert [b for b in gpu_extract.extract_blobs(path) if b.container_format == "trt_engine"] == []


def test_tensorrt_still_claims_an_engine_that_begins_with_its_magic(tmp_path: Path) -> None:
    """The companion the five declines need: tightening to nothing would pass
    them all."""
    p = _make_trt_engine(tmp_path / "model.plan")
    assert TensorRTIngestPlugin().detect(p, p.read_bytes()[:1024]) is True
    assert len(list(TensorRTIngestPlugin().extract(p))) == 1


def test_tensorrt_extract_yields_one_blob(tmp_path: Path) -> None:
    """TRT ingest yields ONE blob — the whole engine file, unparsed —
    with the scanned header fields in ``container_metadata``. The
    embedded cubins are not extracted."""
    p = _make_trt_engine(tmp_path / "model.engine")
    blobs = list(TensorRTIngestPlugin().extract(p))
    assert len(blobs) == 1
    blob = blobs[0]
    assert blob.vendor == "nvidia"
    assert blob.container_format == "trt_engine"


def test_tensorrt_blob_carries_trt_version_metadata(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.engine", trt_version="9.1.0.4")
    blob = next(iter(TensorRTIngestPlugin().extract(p)))
    assert blob.container_metadata.get("trt_version") == "9.1.0.4"


def test_tensorrt_blob_carries_sm_targets(tmp_path: Path) -> None:
    p = _make_trt_engine(
        tmp_path / "model.engine",
        sm_targets=("sm_75", "sm_86", "sm_89"),
    )
    blob = next(iter(TensorRTIngestPlugin().extract(p)))
    sm_targets = blob.container_metadata.get("sm_targets", [])
    assert "sm_75" in sm_targets
    assert "sm_86" in sm_targets
    assert "sm_89" in sm_targets


def test_tensorrt_blob_target_arch_picks_first_sm(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.engine", sm_targets=("sm_80",))
    blob = next(iter(TensorRTIngestPlugin().extract(p)))
    assert blob.target_arch == "sm_80"


def test_tensorrt_blob_carries_cuda_version_hint(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.engine", cuda_version="11.8")
    blob = next(iter(TensorRTIngestPlugin().extract(p)))
    assert blob.container_metadata.get("cuda_version_hint") == "11.8"


def test_tensorrt_blob_carries_platform_tag(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.engine", platform="Linux")
    blob = next(iter(TensorRTIngestPlugin().extract(p)))
    assert blob.container_metadata.get("platform") == "linux"


def test_tensorrt_blob_carries_engine_size(tmp_path: Path) -> None:
    p = _make_trt_engine(tmp_path / "model.engine")
    blob = next(iter(TensorRTIngestPlugin().extract(p)))
    size = blob.container_metadata.get("engine_size_bytes")
    assert isinstance(size, int)
    assert size == p.stat().st_size


def test_tensorrt_handles_truncated_engine(tmp_path: Path) -> None:
    p = tmp_path / "broken.engine"
    p.write_bytes(b"ftrt")  # 4 bytes, way under _MIN_REASONABLE_SIZE
    blobs = list(TensorRTIngestPlugin().extract(p))
    assert blobs == []


def test_tensorrt_dead_beef_magic_recognized(tmp_path: Path) -> None:
    """Older TRT versions (pre-8.5) use the DEADBEEF LE sentinel."""
    p = _make_trt_engine(tmp_path / "model.engine", magic=b"\xef\xbe\xad\xde")
    plugin = TensorRTIngestPlugin()
    blob = next(iter(plugin.extract(p)))
    assert blob.container_metadata["magic_observed"] == "deadbeef_le"


# ---------------------------------------------------------------------------
# ONNX ingest
# ---------------------------------------------------------------------------


def _make_onnx(
    path: Path,
    *,
    ir_version: int = 8,
    producer_name: str = "pytorch",
    producer_version: str = "2.1.0",
    opset_version: int = 17,
    opset_domain: str = "",
) -> Path:
    """Build a minimal valid ONNX protobuf stream for testing.

    Encodes only the few top-level ``ModelProto`` fields the plugin's
    hand-rolled parser cares about. Not a complete ONNX file — the
    real `onnx` library would reject it — but plenty for testing the
    detection + metadata extraction path.
    """
    blob = bytearray()
    # field 1 (ir_version) wire type 0
    blob += b"\x08"
    blob += _encode_varint(ir_version)
    # field 2 (producer_name) wire type 2
    pn = producer_name.encode("utf-8")
    blob += b"\x12" + _encode_varint(len(pn)) + pn
    # field 3 (producer_version) wire type 2
    pv = producer_version.encode("utf-8")
    blob += b"\x1a" + _encode_varint(len(pv)) + pv
    # field 8 (opset_import, repeated) wire type 2
    opset_blob = bytearray()
    if opset_domain:
        dom = opset_domain.encode("utf-8")
        opset_blob += b"\x0a" + _encode_varint(len(dom)) + dom
    opset_blob += b"\x10" + _encode_varint(opset_version)
    blob += b"\x42" + _encode_varint(len(opset_blob)) + opset_blob
    # Padding to satisfy the minimum-size gate
    blob += b"\x00" * 64
    path.write_bytes(bytes(blob))
    return path


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def test_onnx_detect_by_extension(tmp_path: Path) -> None:
    p = _make_onnx(tmp_path / "model.onnx")
    plugin = OnnxIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_onnx_detect_without_extension(tmp_path: Path) -> None:
    p = _make_onnx(tmp_path / "model.bin")
    plugin = OnnxIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_onnx_rejects_random_bytes(tmp_path: Path) -> None:
    p = tmp_path / "junk.bin"
    p.write_bytes(b"\xff" * 256)
    plugin = OnnxIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is False


def test_onnx_extract_yields_zero_blobs(tmp_path: Path) -> None:
    """Zero blobs, and the metadata the parse recovered is in the log."""
    p = _make_onnx(tmp_path / "model.onnx", ir_version=8, producer_name="pytorch")
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(OnnxIngestPlugin().extract(p)))

    assert blobs == []
    assert "ir_version=8" in logged, logged
    assert "producer=pytorch" in logged, logged


def test_onnx_handles_truncated_file(tmp_path: Path) -> None:
    p = tmp_path / "broken.onnx"
    p.write_bytes(b"\x08")  # 1 byte — under minimum
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(OnnxIngestPlugin().extract(p)))

    assert blobs == []
    assert "too small to be a real model" in logged, logged


def test_onnx_parses_ir_version_metadata(tmp_path: Path) -> None:
    """The hand-rolled protobuf parser must correctly recover top-level
    ModelProto fields. Validate via the internal helper since the
    plugin yields no blobs."""
    from gpu_extract.plugins.onnx import _parse_onnx_top_level

    p = _make_onnx(tmp_path / "model.onnx", ir_version=9, producer_name="onnxruntime")
    meta = _parse_onnx_top_level(p.read_bytes())
    assert meta["ir_version"] == 9
    assert meta["producer_name"] == "onnxruntime"


def test_onnx_parses_opset_imports(tmp_path: Path) -> None:
    from gpu_extract.plugins.onnx import _parse_onnx_top_level

    p = _make_onnx(tmp_path / "model.onnx", opset_version=20, opset_domain="ai.onnx")
    meta = _parse_onnx_top_level(p.read_bytes())
    opsets = meta.get("opset_imports", [])
    assert len(opsets) == 1
    assert opsets[0].get("version") == 20
    assert opsets[0].get("domain") == "ai.onnx"


# ---------------------------------------------------------------------------
# TFLite ingest
# ---------------------------------------------------------------------------


def _make_tflite(path: Path, *, identifier: bytes = b"TFL3") -> Path:
    """Build a minimal FlatBuffers file with a valid root offset + the
    TFLite file identifier at byte 4.

    This is not a valid TFLite model — the root Model table fields are
    stubbed — but it covers the plugin's detection + identifier-
    extraction paths.
    """
    root_offset = 16  # arbitrary; just needs to point inside the file
    blob = bytearray()
    blob += struct.pack("<I", root_offset)
    blob += identifier
    blob += b"\x00" * 4  # padding before root table
    blob += b"\x04\x00\x06\x00\x05\x00\x02\x00"  # vtable + table stub
    blob += b"\x00" * 64  # body padding
    path.write_bytes(bytes(blob))
    return path


def test_tflite_detect_by_extension(tmp_path: Path) -> None:
    p = _make_tflite(tmp_path / "model.tflite")
    plugin = TfliteIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_tflite_detect_lite_extension(tmp_path: Path) -> None:
    p = _make_tflite(tmp_path / "model.lite")
    plugin = TfliteIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_tflite_detect_by_identifier_without_extension(tmp_path: Path) -> None:
    p = _make_tflite(tmp_path / "model.bin")
    plugin = TfliteIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is True


def test_tflite_rejects_random_bytes(tmp_path: Path) -> None:
    p = tmp_path / "junk.bin"
    p.write_bytes(b"\x00" * 256)
    plugin = TfliteIngestPlugin()
    assert plugin.detect(p, p.read_bytes()[:1024]) is False


def test_tflite_extract_yields_zero_blobs(tmp_path: Path) -> None:
    """Zero blobs, and the identifier the parse recovered is in the log."""
    p = _make_tflite(tmp_path / "model.tflite")
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(TfliteIngestPlugin().extract(p)))

    assert blobs == []
    assert "schema_version=3" in logged, logged
    assert "identifier=TFL3" in logged, logged


def test_tflite_handles_truncated_file(tmp_path: Path) -> None:
    p = tmp_path / "broken.tflite"
    p.write_bytes(b"\x00")  # 1 byte
    blobs: list = []
    logged = logs_from(lambda: blobs.extend(TfliteIngestPlugin().extract(p)))

    assert blobs == []
    assert "too small to be a real model" in logged, logged


def test_tflite_parses_identifier(tmp_path: Path) -> None:
    from gpu_extract.plugins.tflite import _parse_tflite_top_level

    p = _make_tflite(tmp_path / "model.tflite", identifier=b"TFL3")
    meta = _parse_tflite_top_level(p.read_bytes())
    assert meta["file_identifier"] == "TFL3"
    assert meta["schema_version"] == 3


def test_tflite_handles_alternative_identifier(tmp_path: Path) -> None:
    """A hypothetical TFL2 identifier still parses cleanly."""
    from gpu_extract.plugins.tflite import _parse_tflite_top_level

    p = _make_tflite(tmp_path / "model.tflite", identifier=b"TFL2")
    meta = _parse_tflite_top_level(p.read_bytes())
    assert meta["file_identifier"] == "TFL2"
    assert meta["schema_version"] == 2


def test_safetensors_and_pytorch_dont_overlap_detect(tmp_path: Path) -> None:
    """A safetensors file must not be detected by the PyTorch plugin
    (and vice versa). Catches the "both plugins claim the same file"
    failure mode that would break the matrix's unambiguous-detection
    invariant."""
    st_path = _make_safetensors(tmp_path / "model.safetensors")
    pt_path = _make_pytorch(tmp_path / "model.pt")

    st = SafetensorsIngestPlugin()
    pt = PyTorchIngestPlugin()

    st_head = st_path.read_bytes()[:1024]
    pt_head = pt_path.read_bytes()[:1024]

    assert st.detect(st_path, st_head)
    assert not pt.detect(st_path, st_head)
    assert pt.detect(pt_path, pt_head)
    assert not st.detect(pt_path, pt_head)
