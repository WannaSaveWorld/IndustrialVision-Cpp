"""Device-wide sampled VRAM and native-process RSS, not exact allocation accounting."""
import os,json,time,subprocess
from pathlib import Path
import psutil
import pynvml as nv
from industrialvision.native import native_environment,native_executable

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    nv.nvmlInit();device=nv.nvmlDeviceGetHandleByIndex(0);results={}
    try:
        for precision,mode in [('fp16','serial'),('fp16','async'),('int8-qdq','async')]:
            key=precision+'-'+mode;baseline=nv.nvmlDeviceGetMemoryInfo(device).used;peak=baseline;rss=None;samples=0
            args=[native_executable(root),'--model',f'artifacts/models/yolo26n-{precision}.engine','--input','data/neu/images/test','--output',f'artifacts/final/resource-{key}.jsonl','--backend','trt','--mode',mode,'--preprocess','cuda','--repeat','3','--warmup','20']
            with open(f'work/resource-{key}.log','w',encoding='utf-8') as log:
                p=subprocess.Popen(args,env=native_environment(root),stdout=log,stderr=subprocess.STDOUT)
                while p.poll() is None:
                    peak=max(peak,nv.nvmlDeviceGetMemoryInfo(device).used);samples+=1
                    try:
                        process=psutil.Process(p.pid)
                        rss=max(rss or 0,process.memory_info().rss)
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                    time.sleep(.02)
                if p.returncode:raise RuntimeError('resource run failed: '+key)
            results[key]={'device_vram_baseline_MiB':baseline/2**20,'device_vram_peak_MiB':peak/2**20,'device_vram_peak_minus_baseline_MiB':(peak-baseline)/2**20,'native_rss_peak_MiB':rss/2**20 if rss else None,'samples':samples}
    finally:nv.nvmlShutdown()
    path=Path('artifacts/final/report.json');report=json.loads(path.read_text(encoding='utf-8'));report['resource_samples']={'scope':'20ms sampled device-wide VRAM includes desktop/background applications; process RSS is native executable only; peaks are lower-bound sampled observations','cases':results};path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))
