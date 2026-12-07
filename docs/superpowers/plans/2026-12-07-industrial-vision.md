# IndustrialVision Implementation Plan

> **For agentic workers:** Execute with superpowers:executing-plans; user authorized implementation.

**Goal:** Deliver the approved C++/CUDA inspection project with measured results.
**Architecture:** Python data/model tooling plus C++ interchangeable runtimes and asynchronous slots.
**Tech Stack:** YOLO26, Python, C++17, CUDA, CMake, OpenCV, ONNX Runtime, TensorRT 10.16.
**Spec:** ../specs/2026-12-07-industrial-vision-design.md

## Global Constraints
- Fixed batch=1 float32 NCHW, end-to-end detections [1,K,6].
- Training/validation/test manifests are disjoint; calibration uses training only.
- No invented benchmark or accuracy numbers; no data/engine redistribution.

## Review Focus
- Corrupt images and invalid/nonfinite annotations must fail without silent data loss.
- Odd aspect ratios and padding must agree across CPU/GPU and restore boxes correctly.
- A bounded full queue must unblock on close or failure, without deadlock.
- CUDA/TRT contexts and buffers cannot be reused while in flight.
- INT8 regressions and mismatched model contracts must be visible.

### Task 1: Data and model contract
Files: python/industrialvision/data.py, geometry.py, tests/test_data.py, test_geometry.py.
Interfaces: prepare_neu(source, dest, seed), letterbox(image, size), decode(output, transform, threshold).
- [ ] Write and run failing fixture tests for invalid XML, deterministic disjoint splits, RGB conversion and box restoration.
- [ ] Implement conversion, content audit, split provenance, CPU preprocessing and e2e decoding.
- [ ] Run pytest and commit.

### Task 2: Model lifecycle
Files: train.py, export.py, evaluate.py, cli.py, tests/test_model_contract.py.
Interfaces: train(config), export_onnx(weights,size), evaluate(predictions,labels).
- [ ] Test malformed output and calibration train-only constraints RED then GREEN.
- [ ] Train YOLO26n, export fixed e2e ONNX, build FP32/FP16/INT8 with recorded settings.
- [ ] Verify held-out AP and commit source/configs.

### Task 3: C++ inference and CUDA
Files: CMakeLists.txt, include/iv/*, src/*, tests/cpp/*.
Interfaces: Backend::infer(tensor), preprocess_cpu(image), preprocess_cuda(image,stream), restore(detections).
- [ ] Test geometry, malformed output and backend contract RED then GREEN.
- [ ] Implement RAII and ORT/TRT, fused CUDA resize/color/layout/normalization.
- [ ] Build and compare CPU/CUDA tensors and real model outputs; commit.

### Task 4: Pipeline and benchmarks
Files: include/iv/queue.hpp, src/pipeline.cpp, src/main.cpp, tests/cpp/test_queue.cpp.
Interfaces: Queue<T>::push/pop/close; per-slot stream/context; JSONL result records.
- [ ] Test blocked producer/consumer closure and exception propagation RED then GREEN.
- [ ] Implement bounded input/output queues and per-slot asynchronous execution.
- [ ] Measure serial/async latency percentiles, throughput and accuracy; commit.

### Task 5: Reproduction and delivery
Files: README.md, README.zh-CN.md, scripts/*, docs/results.md, THIRD_PARTY_NOTICES.md.
- [ ] Run full tests, native integration and held-out evaluations.
- [ ] Independent final review, fix important issues with regression tests.
- [ ] Publish measured scope, limitations, dependency versions and reproducible commands.
