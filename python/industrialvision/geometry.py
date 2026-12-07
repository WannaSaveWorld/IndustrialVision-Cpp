from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class Transform:
    width: int
    height: int
    size: int
    scale: float
    resized_w: int
    resized_h: int
    pad_x: int
    pad_y: int

def letterbox(image: np.ndarray, size: int = 320):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1 or size < 1:
        raise ValueError('expected nonempty uint8 BGR image and positive size')
    h,w = image.shape[:2]
    scale = min(size/w, size/h)
    rw,rh = max(1,round(w*scale)),max(1,round(h*scale))
    px,py = (size-rw)//2,(size-rh)//2
    canvas = np.full((size,size,3),114,np.uint8)
    canvas[py:py+rh,px:px+rw] = cv2.resize(image,(rw,rh),interpolation=cv2.INTER_LINEAR)
    tensor = np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
    return tensor,Transform(w,h,size,scale,rw,rh,px,py)

def decode(output: np.ndarray, meta: Transform, threshold: float = .25):
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 6:
        raise ValueError(f'expected end-to-end [1,K,6], got {output.shape}')
    if not 0 <= threshold <= 1: raise ValueError('invalid threshold')
    rows=[]
    for row in output[0]:
        x1,y1,x2,y2,score,cls=map(float,row)
        if not np.isfinite(row).all() or not threshold<=score<=1 or cls<0 or cls!=int(cls): continue
        x1,x2=np.clip((np.array([x1,x2])-meta.pad_x)/meta.scale,0,meta.width)
        y1,y2=np.clip((np.array([y1,y2])-meta.pad_y)/meta.scale,0,meta.height)
        if x2>x1 and y2>y1: rows.append([float(x1),float(y1),float(x2),float(y2),score,int(cls)])
    return rows
