from pathlib import Path
import numpy as np

def calibration_images(dataset, count=256):
    if count<1:raise ValueError('calibration count must be positive')
    if not (Path(dataset)/'images'/'train').is_dir():raise ValueError('training calibration directory missing')
    images=sorted(p for p in (Path(dataset)/'images'/'train').iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'})
    if not images:raise ValueError('no training calibration images')
    # Spread selections through the alphabetically class-grouped manifest.
    return [images[i] for i in np.linspace(0,len(images)-1,min(count,len(images)),dtype=int)]

def validate_output(output):
    if output.ndim!=3 or output.shape[0]!=1 or output.shape[2]!=6 or not np.isfinite(output).all():
        raise ValueError(f'expected finite end-to-end [1,K,6], got {output.shape}')

def train(dataset, epochs=60, size=320, batch=16, project='artifacts/train', seed=42):
    from ultralytics import YOLO
    weights=Path('artifacts/yolo26n.pt')
    return YOLO(str(weights) if weights.exists() else 'yolo26n.pt').train(data=str(Path(dataset).resolve()/'dataset.yaml'),epochs=epochs,imgsz=size,batch=batch,device=0,workers=0,seed=seed,deterministic=True,project=str(Path(project).resolve()),name='yolo26n',exist_ok=False,patience=25,cache=False,plots=True,amp=True,nms=False)

def export_onnx(weights,size=320):
    from ultralytics import YOLO
    return YOLO(str(weights)).export(format='onnx',imgsz=size,batch=1,dynamic=False,simplify=False,opset=17,device='cpu',end2end=True)
