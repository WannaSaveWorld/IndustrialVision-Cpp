# IndustrialVision Cpp

English | [简体中文](README.zh-CN.md)

An offline industrial surface-defect inspection project using YOLO26, C++17,
CUDA preprocessing, ONNX Runtime and TensorRT. This is a public-dataset engineering
project, not a production installation or a new detector architecture.

## Pipeline

NEU annotations → audited splits → YOLO26n training → fixed-shape ONNX → C++
inference → coordinate restoration → predictions and reproducible measurements.

TensorRT additionally supports fused GPU preprocessing, independent execution
contexts/streams, preallocated buffers and a bounded two-slot pipeline. INT8 uses
explicit Q/DQ Conv quantization with training-only calibration. Ranking and
box arithmetic remain floating point. Internal precision must be inspected, not
inferred from the engine filename.

## Own contributions

- Content-hash data audit, deterministic class-stratified split and provenance.
- CPU reference preprocessing, end-to-end `[1,K,6]` contract and box restoration.
- RAII-managed C++ ORT/TRT runtime integration and strict input/output checks.
- Fused CUDA resize/letterbox, BGR→RGB, normalization and HWC→CHW kernel.
- Bounded reader/writer queues, independent TRT slots, drain/cancellation and timing.
- Train-only PTQ, full-split AP evaluation and stage-level benchmark scripts.

The network architecture, pretrained model and training loss come from Ultralytics.
See [third-party sources](THIRD_PARTY_NOTICES.md).

## Data and model contract

The local experiment uses **NEU-DET-corrected, 1,797 images**. It is a third-party
structural cleanup, not an official reannotation. This project creates its own
70/15/15 split by primary annotation class (seed 42), recorded in `manifest.json`.
It must not be compared as if it used another paper's official split.

Classes: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.
No test image is used in training or INT8 calibration. Checkpoint selection uses
validation AP with **`nms=False`**, matching the exported end-to-end branch.

Input: fixed batch 1, RGB float32 `[1,3,320,320]`, range 0–1, padding 114.
Output: float32 `[1,300,6]` in input-pixel xyxy, score, class order; no extra NMS.
CUDA bilinear rounding can differ from OpenCV by one intensity level; its impact
is evaluated separately from precision changes.

## Python setup

Use Python 3.12 and a CUDA-enabled PyTorch build supporting your GPU. The verified
host uses RTX 5060 / CUDA toolkit 12.8 / TensorRT 10.16.1.11. Install matching
GPU dependencies before the package; use an isolated environment.

```powershell
python -m pip install -e ".[dev,bench]"
python -m pytest -q --basetemp work/pytest
python scripts/download_neu.py
industrialvision prepare path/to/NEU-DET-corrected data/neu
python scripts/train_baseline.py
```

Use the resulting `best.pt` under `artifacts/train_e2e/yolo26n/weights/`.

```powershell
python scripts/export_and_build.py --weights artifacts/train_e2e/yolo26n/weights/best.pt --precision fp16
```

The final reproduction runner builds and evaluates all supported precisions,
checks eager FP32 alignment, samples resources and writes the results report:

```powershell
python scripts/reproduce.py
```

After a verified model/SDK-matched engine build, `--skip-build` reruns evaluation
and benchmarking without rebuilding. It validates cached engine provenance.
Install TensorRT 10.16 Python bindings and matching libraries separately before
building engines. INT8 uses `scripts/quantize_explicit.py`; legacy implicit
calibration is deliberately not used after an observed Myelin build failure.

## Native build

Install CMake, an x64 C++17 compiler, CUDA 12.8+, OpenCV C++ SDK, TensorRT 10.16
SDK, ONNX Runtime 1.23.2 SDK, and nlohmann/json headers. Supply SDK paths explicitly:

```text
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTENSORRT_ROOT=/path/to/trt -DONNXRUNTIME_ROOT=/path/to/ort -DOpenCV_DIR=/path/to/opencv/cmake -DJSON_INCLUDE=/path/to/json/include
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

CUDA architecture defaults to 120 (RTX 5060); override `CMAKE_CUDA_ARCHITECTURES`
for a different GPU. On Windows the executable gets the matching ORT DLL next
to it because System32 contains an older ORT that takes precedence over PATH.
Other SDK runtime DLLs must be on the process PATH. Do not overwrite OS DLLs.

`scripts/build_native.ps1` and `scripts/run_native.ps1` are convenience helpers
for this host's project-local `.tools` layout; generic CMake SDK paths are the
portable build route. The verified native ORT SDK is CPU-only; Python ORT CUDA
is an additional reference. Do not interpret CPU vs GPU throughput as an isolated
backend optimization.

```text
industrialvision --model model.engine --input data/neu/images/test --backend trt --mode serial --preprocess cpu --output artifacts/results/trt-cpu.jsonl
industrialvision --model model.engine --input data/neu/images/test --backend trt --mode async --preprocess cuda --output artifacts/results/trt-async.jsonl --warmup 20 --repeat 3
industrialvision --model model.onnx --input data/neu/images/test --backend ort --mode serial --preprocess cpu --output artifacts/results/ort.jsonl
python scripts/evaluate_predictions.py artifacts/results/ort.jsonl
```

## Measurements

Accuracy evaluation requires exactly one prediction record for every held-out
image. Repeated benchmark outputs must not be used directly as accuracy inputs.
Warmup is excluded. Report inference-only CUDA event timings, service time and
read/queue/compute latency separately. Wall throughput includes loading, queues
and JSONL output. Concurrent streams may improve throughput while increasing latency.

Results and limitations are documented in [the results report](docs/results.md).
Data, weights, SDK binaries and hardware-specific engine files are not committed.
