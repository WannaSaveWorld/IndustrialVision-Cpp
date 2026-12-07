# IndustrialVision design

Approved scope: user requested implementation on 2026-12-07 following the agreed complete-project proposal.

Build an offline NEU-DET inspection system: YOLO26n training, shared end-to-end output contract,
C++17 ONNX Runtime and TensorRT backends, fused CUDA preprocessing, bounded asynchronous pipeline,
FP16 and calibrated INT8, complete accuracy and latency evaluation. No Qt, robot hardware, new network
architecture or second detector. English README primary; Chinese secondary. Real measurements only.

Architecture: Python owns dataset preparation, training, ONNX export, calibration and evaluation.
C++ owns image loading, CPU/CUDA preprocessing, inference, coordinate restoration, JSONL outputs,
timing and bounded pipeline. Keep CPU reference and serial runner for independent verification.
YOLO26 export is fixed batch=1 float32 NCHW input and end-to-end [1,K,6] xyxy/score/class output.
Models and test data are never mixed with training/calibration; split manifests record hashes.
Nonfinite outputs, invalid boxes, corrupt inputs and mismatched model contracts fail explicitly.

Alternatives considered: YOLO11 reduces migration effort but repeats existing work; YOLO26 selected
by user. TensorRT-only is simpler but lacks independent backend comparison; ORT+TRT selected.
INT8 is part of delivery, speed/accuracy gains are measured rather than promised.
Use installed TRT 10.16 initially; pin APIs to the actual installed version. No SDK path hardcoding
in portable source. Each in-flight TRT slot owns its execution context, stream and buffers.
Inference events protect slot reuse; drain on EOS; propagate worker exceptions and close queues.

Acceptance: real C++ build, CPU/GPU preprocessing comparison on adversarial image sizes,
ORT/TRT prediction alignment, full held-out detection metrics, serial/async repeated benchmarks,
INT8 calibration and held-out evaluation, reproducible scripts and honest limitations.
