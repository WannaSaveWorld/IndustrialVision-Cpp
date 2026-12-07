# Third-party sources

- Ultralytics YOLO26 / ultralytics 8.4.220: https://github.com/ultralytics/ultralytics (AGPL-3.0). Training, weights and model definitions are upstream work.
- NVIDIA TensorRT 10.16.1: https://github.com/NVIDIA/TensorRT/tree/release/10.16 . SDK binaries have separate NVIDIA terms. No SDK binaries are redistributed.
- CUDA 12.8: NVIDIA CUDA toolkit; no toolkit redistribution.
- OpenCV 4.12: https://github.com/opencv/opencv (Apache-2.0).
- ONNX Runtime 1.23.2: Microsoft (MIT). Headers/CPU SDK retrieved from the csukuangfj/onnxruntime-libs release mirror after upstream URLs returned 404. Runtime version verified; no SDK committed.
- nlohmann/json 3.12.0: https://github.com/nlohmann/json (MIT); external header, not committed.
- NEU Surface Defect Database: Song et al., Northeastern University. Experiment uses KeenForgeAI/NEU-DET-corrected, 1,797 images, not the original 1,800-image release. See its README for removal of duplicate/near-duplicate images and duplicate boxes. Original data license is not explicitly stated by the original authors; dataset and trained weights are not redistributed here.
- Portable local MSVC setup used mmozeiko's portable-msvc downloader (https://gist.github.com/mmozeiko/7f3162ec2988e81e56d5c4e22cde9977). Downloaded Microsoft payloads were SHA-256 verified. This helper is not a part of the inspection algorithm and is not redistributed in this repository.

Project-owned work: dataset auditing/conversion; preprocessing and decoding contracts; C++ runtime integration; fused CUDA preprocessing; bounded pipeline and cancellation; calibration/evaluation/reproduction scripts. No claim of inventing YOLO26, TensorRT or the underlying detection architecture.
