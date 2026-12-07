from pathlib import Path
import argparse
from industrialvision.model import export_onnx
from industrialvision.deploy import build_engine

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',default='artifacts/train_e2e/yolo26n/weights/best.pt');p.add_argument('--precision',choices=['fp32','fp16'],required=True);p.add_argument('--size',type=int,default=320);a=p.parse_args()
    model=Path(a.weights).with_suffix('.onnx')
    if not model.exists():export_onnx(a.weights,a.size)
    build_engine(model,f'artifacts/models/yolo26n-{a.precision}.engine',a.precision,'data/neu')
