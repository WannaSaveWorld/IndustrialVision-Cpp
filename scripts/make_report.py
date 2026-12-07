from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    r=json.loads(Path('artifacts/final/report.json').read_text(encoding='utf-8'))
    lines=['# Measured results','',f"GPU: {r['environment']['gpu']}. TensorRT {r['environment']['tensorrt']}. Input 320×320, batch 1.",'',
           f"Dataset: third-party NEU-DET-corrected. Splits: {r['split_counts']}. Seed 42. Checkpoint selection and export use the same NMS-free branch.",'',
           '| Pipeline | mAP50 | mAP50–95 |','|---|---:|---:|']
    for name,m in r['metrics'].items():lines.append(f"| {name} | {m['mAP50']:.4f} | {m['mAP50_95']:.4f} |")
    lines+=['','## Repeated throughput measurements','',
            'Each cell summarizes three complete runs over the 273 test images repeated three times (819 frames/run), after 20 warmups per slot. No training ran concurrently. Wall time includes disk reads, queues and JSONL writes.','',
            '| Precision / preprocessing / pipeline | FPS median [min,max] | Mean service ms | Queue-inclusive p95 ms (median across runs) |','|---|---:|---:|---:|']
    keys=[];values=[]
    for name,samples in r['benchmarks'].items():
        fps=[s['throughput_fps'] for s in samples];service=[s['service_without_queue_ms']['mean'] for s in samples];p95=[s['latency_including_read_and_queue_ms']['p95'] for s in samples]
        lines.append(f"| {name} | {np.median(fps):.1f} [{min(fps):.1f}, {max(fps):.1f}] | {np.median(service):.3f} | {np.median(p95):.3f} |")
        keys.append(name);values.append(np.median(fps))
    if 'resource_samples' in r:
        lines+=['','## Sampled resources','',r['resource_samples']['scope'],'','| Case | VRAM baseline MiB | Peak MiB | Native RSS peak MiB |','|---|---:|---:|---:|']
        for key,v in r['resource_samples']['cases'].items():lines.append(f"| {key} | {v['device_vram_baseline_MiB']:.1f} | {v['device_vram_peak_MiB']:.1f} | {v['native_rss_peak_MiB'] if v['native_rss_peak_MiB'] is not None else 'not observed'} |")
    lines+=['','## Interpretation and limits','',
            '- Recommended deployment: TensorRT FP16. In this experiment Conv INT8 PTQ reduced accuracy and did not improve throughput; it is retained as a measured comparison, not the default.',
            '- ORT C++ uses a CPU SDK; Python ORT CUDA is a separate reference. CPU/GPU timings are not a backend-only comparison.',
            '- FP16 and INT8 use float32 external I/O. INT8 is explicit Conv Q/DQ with floating-point ranking/box operations; inspect the detailed engine layer report before claiming all-INT8 execution.',
            '- CUDA/OpenCV interpolation may differ by one intensity level. CPU/CUDA accuracy rows separate that effect from quantization.',
            '- Async aims at throughput; its queue-inclusive latency can increase. Results depend on the GPU, clocks, WDDM and competing desktop applications.',
            '- Small public-dataset experiment; no factory acceptance, camera integration, cross-dataset generalization or production claim.',
            '- The project uses confidence-ranked matching from pinned Ultralytics 8.4.220. A regression test prevents a low-confidence higher-IoU duplicate from stealing a target from a higher-confidence detection.',
            '- SHA-256 model identities and raw run summaries are retained in artifacts/final/report.json locally. Trained weights and data are not redistributed.','']
    Path('docs/results.md').write_text('\n'.join(lines),encoding='utf-8')
    Path('docs/results-summary.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(10,5));ax.barh(keys,values,color='#287d8e');ax.set_xlabel('End-to-end throughput (frames/s), median of 3 runs');ax.invert_yaxis();fig.tight_layout();fig.savefig('docs/throughput.svg');plt.close(fig)
    print('results report written')
if __name__=='__main__':main()
