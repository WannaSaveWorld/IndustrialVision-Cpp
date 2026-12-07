# Implementation ledger — 2026-12-07-industrial-vision

- User approved the full scope and requested implementation; no additional plan approval needed.
- New standalone repository D:/IndustrialVision-Cpp on implementation branch; no existing checkout changed.
- Base Python 3.12 / torch 2.11 cu128 / ultralytics 8.4.220 / ORT 1.23.2 / TRT 10.16.1.11.
- GPU RTX 5060 8 GB. Compiler/toolkit provisioning in progress.
- Ruling: use project-local venv with read-only inherited installed GPU packages, install additions locally.
- Ruling: no Qt, second model or OpenVINO; full approved functionality remains in scope.
- Data: third-party corrected NEU-DET, 1,797 images, split 70/15/15; not original release. Duplicate content rejected.
- Native MSVC 14.44 + WinSDK 26100 + CUDA 12.8 installed locally with SHA-256 verified payloads. OpenCV 4.12.
- Python tests 12 passed; native queue and CUDA reference tests 2 passed, actual RTX 5060 execution.
- Ruling: native ORT uses version-matched 1.23.2 CPU SDK; Python ORT CUDA is additional GPU reference. SDK GPU download not required; do not compare CPU/GPU as backend-only speedup.
- Fixed Windows loader selecting System32 ORT 1.17: matching SDK DLL copied app-local by CMake.
- Initial 60-epoch experiment selected NMS-branch checkpoints; superseded by 100-epoch run with nms=False and validation selecting the deployment branch.
- Legacy implicit INT8 hit Myelin build failure. Explicit Q/DQ Conv PTQ with unquantized FP32 biases built and ran successfully; final evaluation uses explicit method.
- CUDA/OpenCV uint8 resize rounding tolerance is 1/255; CPU/GPU accuracy measured separately.
