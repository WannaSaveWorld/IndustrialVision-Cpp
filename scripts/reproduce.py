"""Run after training/building. Never benchmark while training uses the same GPU."""
import os,sys,subprocess,json,hashlib,platform
from pathlib import Path
os.environ['YOLO_CONFIG_DIR']=str(Path('.tools/ultralytics').resolve())
import torch
import ultralytics,onnxruntime,tensorrt
from industrialvision.model import export_onnx
from industrialvision.deploy import build_engine
from industrialvision.evaluate import evaluate_jsonl
from industrialvision.native import native_environment,native_executable

ROOT=Path(__file__).resolve().parents[1]
def run(args,log):
    with open(log,'w',encoding='utf-8') as f:subprocess.run(args,cwd=ROOT,env=native_environment(ROOT),stdout=f,stderr=subprocess.STDOUT,check=True)

def native(model,output,mode='serial',prep='cpu',backend='trt',repeat=1):
    args=[native_executable(ROOT),'--model',str(model),'--input','data/neu/images/test','--output',str(output),'--backend',backend,'--mode',mode,'--preprocess',prep,'--repeat',str(repeat),'--warmup','20']
    run(args,Path('work')/(output.stem+'.log'))

if __name__=='__main__':
    os.chdir(ROOT)
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--weights',default='artifacts/train_e2e/yolo26n/weights/best.pt');parser.add_argument('--skip-build',action='store_true');args=parser.parse_args()
    weights=Path(args.weights)
    if not args.skip_build:
        model=Path(export_onnx(weights,320))
        for prec in ['fp32','fp16']:
            print('build',prec,flush=True);build_engine(model,f'artifacts/models/yolo26n-{prec}.engine',prec)
        run([sys.executable,'scripts/quantize_explicit.py','--onnx',str(model)],'work/explicit-int8-final.log')
    else:
        model=weights.with_suffix('.onnx');expected=hashlib.sha256(model.read_bytes()).hexdigest()
        for prec in ['fp32','fp16','int8-qdq']:
            engine=Path(f'artifacts/models/yolo26n-{prec}.engine');meta=json.loads(engine.with_suffix('.metadata.json').read_text())
            source_hash=meta['calibration_provenance']['source_onnx_sha256'] if prec=='int8-qdq' else meta['onnx_sha256']
            if source_hash!=expected or meta['engine_sha256']!=hashlib.sha256(engine.read_bytes()).hexdigest() or meta['tensorrt']!=tensorrt.__version__ or meta['gpu']!=torch.cuda.get_device_name(0):raise ValueError('cached engine provenance mismatch')
    out=Path('artifacts/final');out.mkdir(parents=True,exist_ok=True)
    cases=[('ort-cpu',model,'ort','cpu'),('trt-fp32-cpu',Path('artifacts/models/yolo26n-fp32.engine'),'trt','cpu'),
           ('trt-fp16-cpu',Path('artifacts/models/yolo26n-fp16.engine'),'trt','cpu'),('trt-fp16-cuda',Path('artifacts/models/yolo26n-fp16.engine'),'trt','cuda'),
           ('trt-int8-cpu',Path('artifacts/models/yolo26n-int8-qdq.engine'),'trt','cpu'),('trt-int8-cuda',Path('artifacts/models/yolo26n-int8-qdq.engine'),'trt','cuda')]
    metrics={}
    for name,path,backend,prep in cases:
        print('evaluate',name,flush=True);pred=out/(name+'.jsonl');native(path,pred,prep=prep,backend=backend)
        metrics[name]=evaluate_jsonl(pred,'data/neu')
    run([sys.executable,'scripts/predict_python.py','--model',str(model),'--input','data/neu/images/test','--output',str(out/'ort-python-cuda.jsonl')],'work/ort-python-final.log')
    metrics['ort-python-cuda']=evaluate_jsonl(out/'ort-python-cuda.jsonl','data/neu')
    benchmarks={}
    for prec in ['fp16','int8-qdq']:
        for prep in ['cpu','cuda']:
            for mode in ['serial','async']:
                key=f'{prec}-{prep}-{mode}';samples=[]
                for trial in range(3):
                    path=out/f'bench-{key}-{trial}.jsonl'
                    native(Path(f'artifacts/models/yolo26n-{prec}.engine'),path,mode,prep,repeat=3)
                    samples.append(json.loads(Path(str(path)+'.summary.json').read_text()))
                benchmarks[key]=samples
    manifest=json.loads(Path('data/neu/manifest.json').read_text())
    env={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'ultralytics':ultralytics.__version__,'onnxruntime_python':onnxruntime.__version__,'tensorrt':tensorrt.__version__,'gpu':torch.cuda.get_device_name(0)}
    report={'environment':env,'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'onnx_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'split_counts':{s:sum(r['split']==s for r in manifest['records']) for s in ['train','val','test']},'metrics':metrics,'benchmarks':benchmarks}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    run([sys.executable,'scripts/predict_pytorch.py'],'work/pytorch-cpu-final.log')
    run([sys.executable,'scripts/verify_alignment.py'],'work/alignment-final.log')
    run([sys.executable,'scripts/profile_resources.py'],'work/resources-final.log')
    run([sys.executable,'scripts/make_report.py'],'work/report-final.log')
    print('complete',out/'report.json',flush=True)
