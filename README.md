# gpu-extract

Pull GPU machine code out of the containers it ships in.

A GPU kernel almost never arrives as a bare file. It is wrapped in a fatbin,
which is linked into a host ELF, PE or Mach-O; or it is buried in a model
container, or in a firmware image. Before anything can disassemble or analyse
it, something has to get it out and say where it came from.

That is all this package does. It hands back a `GPUCodeBlob` — the raw bytes,
the vendor, the target architecture, and the path it was found down — and
stops. Nothing here disassembles, analyses or judges the code it produces.

```python
from pathlib import Path
import gpu_extract

for blob in gpu_extract.extract_blobs(Path("app.exe")):
    print(blob.vendor, blob.target_arch, len(blob.raw_bytes), blob.extraction_path)
```

`extract_blobs` runs every extractor that claims the file. One that fails is
reported and skipped, so a single malformed container in a directory does not
stop the rest.

If you need to know *which* extractor claimed a file, or to tell "recognised
but empty" apart from "not recognised", drive the loop yourself:

```python
path = Path("app.exe")
head = path.open("rb").read(gpu_extract.DETECT_HEAD_BYTES)

for plugin in gpu_extract.iter_plugins():
    if plugin.detect(path, head):
        for blob in plugin.extract(path):
            print(plugin.name, blob.target_arch)
```

`DETECT_HEAD_BYTES` is 1024 — the head size every extractor is written
against. Pass fewer and one may miss a file it could have handled; passing
more is harmless.

## What it opens

### Unpacked — device code is carved out of the container

| | formats | what comes out |
|---|---|---|
| **Host binaries** | ELF, PE (`.exe`/`.dll`), Mach-O | the embedded containers, then their contents — NVIDIA, HIP, oneAPI/SYCL and OpenMP offload sections |
| **NVIDIA** | cubin, fatbin | the cubin itself; one blob per cubin inside a fatbin (PTX entries in a fatbin are skipped) |
| **AMD** | code objects (`.co`/`.hsaco`), clang offload bundles, HIP fatbins | one blob per AMD entry; non-AMD entries are skipped |
| **Intel** | ZE binaries (zebin) | the code object |
| **Apple** | Metal shader Mach-O images, `.metallib` | raw AGX code from `__compute` / `__fragment` / `__vertex` / `__kernel` / `__visible`. `target_arch` is left `unknown` — the exact AGX generation is not always recoverable |
| **NVIDIA firmware** | GSP (RISC-V) — **experimental** | a wrapper blob, plus one per nested RISC-V ELF found in `.fwimage` |
| | VBIOS / NVGI Option ROM — **experimental** | the whole image, plus one x86 blob per embedded legacy PCI Option ROM |
| | Falcon microcontroller — **experimental** | the firmware blob. Heavy-Secure containers come out whole and are often encrypted; `container_format` says which |

### Recognised and recorded, but not unpacked

These do yield a `GPUCodeBlob`, but it holds the input file itself rather than
anything carved out of it. What you gain is the identification and the parsed
metadata.

| | format | what comes out |
|---|---|---|
| **NVIDIA** | PTX | one blob of the `.ptx` text; `.target` and the `.entry` names in `container_metadata` |
| **Portable** | SPIR-V | one blob of the module; version, generator and entry-point names in `container_metadata` |
| **Model containers** | TensorRT (`.engine`/`.plan`/`.trt`) — **experimental** | one blob holding the entire engine file. The embedded cubins are **not** extracted: that needs libnvinfer or a clean-room deserializer |

### Recognised only — no blobs at all

Detection and a log line; `extract()` yields nothing. These formats carry
weights and graphs, not GPU code — the kernels are generated at runtime by the
framework.

| format | what it logs |
|---|---|
| PyTorch (`.pt`/`.pth`/`.ckpt`) | the archive version, plus a warning if the pickle stream contains bytes common to RCE chains — that is a byte scan, not a pickle disassembly, so treat a hit as a prompt to look, not a finding |
| safetensors | the producing framework and the tensor count |
| ONNX — **experimental** | ir_version, producer name and version, opset imports |
| TFLite — **experimental** | the schema version and file identifier |

### Several vendors from one host binary

A PE or Mach-O host image can carry `.nv_fatbin` and `.hip_fatbin` side by
side, and both come out.

The same holds for ELF. All three host plugins share one section table
covering NVIDIA, HIP, oneAPI/SYCL and OpenMP offload, and identify each
payload by its own magic rather than by the section it came from — so a ROCm
executable whose `.hip_fatbin` holds a clang offload bundle is unpacked by the
bundle reader without ELF needing to know what a bundle is.

Detection walks the section header table rather than scanning the start of the
file. That distinction is load-bearing on ELF: section names live in
`.shstrtab` near the end, so a head-scan misses them. A real ROCm host binary
went undetected by every plugin until this was fixed.

### Experimental plugins

`falcon`, `gsp`, `nvgi`, `onnx`, `tensorrt` and `tflite` are marked
experimental above. They are kept deliberately, but the marking is the point:
none of them has a committed fixture, so nothing in the test suite runs them
against a real file, and `gsp` and `nvgi` have no test coverage at all. They
were written against a handful of real images — one A100 VBIOS, two GSP
firmware builds — for formats that are undocumented. Everything not marked
experimental is exercised by a committed fixture on every test run.

## Disassembling what comes out

This package deliberately stops at the bytes. To disassemble them, the Ghidra
processor modules for these ISAs are open too:

- [ghidra-cuda](https://github.com/xpu-forge/ghidra-cuda) — NVIDIA SASS
- [ghidra-amdgpu](https://github.com/xpu-forge/ghidra-amdgpu) — AMD GCN / RDNA / CDNA
- [ghidra-intelgpu](https://github.com/xpu-forge/ghidra-intelgpu) — Intel Gen12 / Xe
- [ghidra-applegpu](https://github.com/xpu-forge/ghidra-applegpu) — Apple AGX

Each ships a Ghidra loader, so a blob written to disk opens directly.

## Adding a format

Plugins are found through the `gpu_extract.plugins` entry point, so a third
party can add a container without this package knowing about it. Implement
`detect()` and `extract()` from `gpu_extract.base.IngestPlugin`, register the
entry point, and `iter_plugins()` will pick it up.

## Install

gpu-extract is not published on PyPI. Install it from a tag of this
repository, replacing `<tag>` with the version you want:

```bash
pip install "git+https://github.com/xpu-forge/gpu-extract@<tag>"        # everything except Windows PE support
pip install "gpu-extract[pe] @ git+https://github.com/xpu-forge/gpu-extract@<tag>"  # adds pefile, needed to read .exe / .dll input
```

The `pe` extra is not optional in practice for PE input: without `pefile`
installed the PE plugin is still discovered and still loads, but its `detect()`
returns `False` for every file, so `.exe` and `.dll` inputs are skipped without
an error. Every other format works with the base install.

From a checkout:

```bash
pip install -e ".[dev]"
pytest -q
```

Requires Python 3.11+.

## Licence

AGPL-3.0-or-later. See [LICENSE](LICENSE).
