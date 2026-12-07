# Implementation ledger — 2026-12-07-industrial-vision

- User approved the full scope and requested implementation; no additional plan approval needed.
- New standalone repository D:/IndustrialVision-Cpp on implementation branch; no existing checkout changed.
- Base Python 3.12 / torch 2.11 cu128 / ultralytics 8.4.220 / ORT 1.23.2 / TRT 10.16.1.11.
- GPU RTX 5060 8 GB. Compiler/toolkit provisioning in progress.
- Ruling: use project-local venv with read-only inherited installed GPU packages, install additions locally.
- Ruling: no Qt, second model or OpenVINO; full approved functionality remains in scope.
