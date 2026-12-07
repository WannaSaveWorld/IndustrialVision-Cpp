from pathlib import Path
import json
import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class,box_iou,_match_iou

def evaluate_jsonl(predictions,dataset,split='test',classes=6):
    root=Path(dataset);rows=[json.loads(line) for line in Path(predictions).read_text(encoding='utf-8').splitlines() if line.strip()]
    expected={p.stem for p in (root/'images'/split).iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}}
    if len(rows)!=len(expected) or {r['id'] for r in rows}!=expected:raise ValueError('predictions must cover each split image exactly once')
    stats=[];thresholds=torch.linspace(.5,.95,10)
    for r in rows:
        labels=np.loadtxt(root/'labels'/split/(r['id']+'.txt'),ndmin=2,dtype=np.float32)
        if labels.shape[1]!=5:raise ValueError('invalid labels')
        wh=np.array([r['width'],r['height']],np.float32);center=labels[:,1:3]*wh;extent=labels[:,3:5]*wh
        boxes=np.concatenate([center-extent/2,center+extent/2],axis=1)
        pred=np.array(r['detections'],dtype=np.float32).reshape(-1,6)
        pred=pred[np.argsort(-pred[:,4],kind='stable')]
        correct=np.zeros((len(pred),10),dtype=bool)
        if len(pred):
            iou=box_iou(torch.from_numpy(boxes),torch.from_numpy(pred[:,:4])).numpy()
            same=labels[:,0:1]==pred[:,5][None]
            correct=_match_iou(iou*same,thresholds.numpy())
        stats.append((correct,pred[:,4],pred[:,5],labels[:,0]))
    arrays=[np.concatenate([s[i] for s in stats],axis=0) for i in range(4)]
    result=ap_per_class(*arrays,plot=False)
    ap,ids=result[5],result[6]
    return {'images':len(rows),'split':split,'mAP50':float(ap[:,0].mean()) if ap.size else 0.,'mAP50_95':float(ap.mean()) if ap.size else 0.,
            'per_class':{str(int(k)):{'AP50':float(a[0]),'AP50_95':float(a.mean())} for k,a in zip(ids,ap)},
            'scope':'Ultralytics 8.4.220 confidence-ranked greedy matching and AP integration; continuous xyxy labels; fixed project decoding; no COCO crowd/ignore handling'}
