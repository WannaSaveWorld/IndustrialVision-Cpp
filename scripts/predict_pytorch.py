"""Independent FP32 eager reference for the same preprocessing/decoding contract."""
import json
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from industrialvision.geometry import letterbox,decode
from industrialvision.evaluate import evaluate_jsonl
from industrialvision.model import validate_output

if __name__=='__main__':
    model=YOLO('artifacts/train_e2e/yolo26n/weights/best.pt').model
    model.end2end=True;model.eval();model.float();model.fuse()
    out=Path('artifacts/final/pytorch-cpu.jsonl')
    with torch.inference_mode(),out.open('w',encoding='utf-8') as f:
        for path in sorted(Path('data/neu/images/test').glob('*.jpg')):
            im=cv2.imread(str(path));x,t=letterbox(im,320);result=model(torch.from_numpy(x))
            y=(result[0] if isinstance(result,tuple) else result).numpy();validate_output(y)
            f.write(json.dumps({'id':path.stem,'width':im.shape[1],'height':im.shape[0],'detections':decode(y,t,.001)})+'\n')
    p=out.parent/'report.json';r=json.loads(p.read_text(encoding='utf-8'));r['metrics']['pytorch-cpu']=evaluate_jsonl(out,'data/neu');p.write_text(json.dumps(r,indent=2),encoding='utf-8');print(r['metrics']['pytorch-cpu'])
