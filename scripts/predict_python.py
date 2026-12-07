import argparse,json,time
from pathlib import Path
import cv2
import numpy as np
import torch  # Load the matched CUDA/cuDNN DLLs before ORT on Windows.
import onnxruntime as ort
from industrialvision.geometry import letterbox,decode
from industrialvision.model import validate_output

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--provider',default='CUDAExecutionProvider');p.add_argument('--size',type=int,default=320);a=p.parse_args()
    session=ort.InferenceSession(a.model,providers=[a.provider,'CPUExecutionProvider'])
    if a.provider not in session.get_providers():raise RuntimeError('requested provider unavailable')
    files=sorted(p for p in Path(a.input).iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'});out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8') as f:
        for path in files:
            im=cv2.imread(str(path));tensor,meta=letterbox(im,a.size);r=session.run(None,{session.get_inputs()[0].name:tensor})[0];validate_output(r)
            f.write(json.dumps({'id':path.stem,'width':im.shape[1],'height':im.shape[0],'detections':decode(r,meta,.001)})+'\n')
    print('predicted',len(files),session.get_providers())
