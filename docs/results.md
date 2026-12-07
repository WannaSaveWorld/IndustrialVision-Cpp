# Measured results

GPU: NVIDIA GeForce RTX 5060. TensorRT 10.16.1.11. Input 320×320, batch 1.

Dataset: third-party NEU-DET-corrected. Splits: {'train': 1257, 'val': 267, 'test': 273}. Seed 42. Checkpoint selection and export use the same NMS-free branch.

| Pipeline | mAP50 | mAP50–95 |
|---|---:|---:|
| ort-cpu | 0.7364 | 0.4149 |
| trt-fp32-cpu | 0.7364 | 0.4149 |
| trt-fp16-cpu | 0.7377 | 0.4157 |
| trt-fp16-cuda | 0.7356 | 0.4155 |
| trt-int8-cpu | 0.6585 | 0.3394 |
| trt-int8-cuda | 0.6538 | 0.3414 |
| ort-python-cuda | 0.7363 | 0.4149 |
| pytorch-cpu | 0.7364 | 0.4149 |

## Repeated throughput measurements

Each cell summarizes three complete runs over the 273 test images repeated three times (819 frames/run), after 20 warmups per slot. No training ran concurrently. Wall time includes disk reads, queues and JSONL writes.

| Precision / preprocessing / pipeline | FPS median [min,max] | Mean service ms | Queue-inclusive p95 ms (median across runs) |
|---|---:|---:|---:|
| fp16-cpu-serial | 480.9 [475.8, 486.8] | 2.062 | 18.764 |
| fp16-cpu-async | 520.0 [498.4, 554.8] | 2.019 | 20.846 |
| fp16-cuda-serial | 564.1 [529.5, 574.0] | 1.696 | 11.312 |
| fp16-cuda-async | 581.9 [532.9, 591.6] | 1.702 | 11.365 |
| int8-qdq-cpu-serial | 419.4 [415.8, 434.3] | 2.366 | 21.363 |
| int8-qdq-cpu-async | 482.1 [465.2, 489.4] | 2.279 | 17.088 |
| int8-qdq-cuda-serial | 472.2 [466.6, 490.5] | 2.070 | 13.685 |
| int8-qdq-cuda-async | 486.5 [479.8, 493.0] | 2.168 | 15.412 |

## Sampled resources

20ms sampled device-wide VRAM includes desktop/background applications; process RSS is native executable only; peaks are lower-bound sampled observations

| Case | VRAM baseline MiB | Peak MiB | Native RSS peak MiB |
|---|---:|---:|---:|
| fp16-serial | 1861.6 | 2002.8 | 272.0390625 |
| fp16-async | 1856.7 | 2014.5 | 270.2265625 |
| int8-qdq-async | 1865.4 | 2032.7 | 293.3828125 |

## Interpretation and limits

- Recommended deployment: TensorRT FP16. In this experiment Conv INT8 PTQ reduced accuracy and did not improve throughput; it is retained as a measured comparison, not the default.
- ORT C++ uses a CPU SDK; Python ORT CUDA is a separate reference. CPU/GPU timings are not a backend-only comparison.
- FP16 and INT8 use float32 external I/O. INT8 is explicit Conv Q/DQ with floating-point ranking/box operations; inspect the detailed engine layer report before claiming all-INT8 execution.
- CUDA/OpenCV interpolation may differ by one intensity level. CPU/CUDA accuracy rows separate that effect from quantization.
- Async aims at throughput; its queue-inclusive latency can increase. Results depend on the GPU, clocks, WDDM and competing desktop applications.
- Small public-dataset experiment; no factory acceptance, camera integration, cross-dataset generalization or production claim.
- The project uses confidence-ranked matching from pinned Ultralytics 8.4.220. A regression test prevents a low-confidence higher-IoU duplicate from stealing a target from a higher-confidence detection.
- SHA-256 model identities and raw run summaries are retained in artifacts/final/report.json locally. Trained weights and data are not redistributed.
