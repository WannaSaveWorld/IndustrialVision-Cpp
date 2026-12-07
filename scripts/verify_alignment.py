import json
from pathlib import Path
import numpy as np

def compare(reference,candidate,threshold=.25):
    a={r['id']:r for r in reference};b={r['id']:r for r in candidate}
    if a.keys()!=b.keys():raise ValueError('alignment image IDs differ')
    total=0;ious=[];score_errors=[];missed=0
    for key,r in a.items():
        ds=[x for x in r['detections'] if x[4]>=threshold];others=b[key]['detections'];used=set()
        for x in ds:
            total+=1;best=-1;best_iou=0
            for j,y in enumerate(others):
                if j in used or x[5]!=y[5]:continue
                intersection=max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))
                union=(x[2]-x[0])*(x[3]-x[1])+(y[2]-y[0])*(y[3]-y[1])-intersection
                iou=intersection/union if union>0 else 0
                if iou>best_iou:best,best_iou=j,iou
            if best>=0 and best_iou>=.5:
                used.add(best);ious.append(best_iou);score_errors.append(abs(x[4]-others[best][4]))
            else:missed+=1
    return {'reference_boxes_at_confidence':threshold,'count':total,'matched_iou_ge_05':len(ious),'missed':missed,'mean_matched_iou':float(np.mean(ious)) if ious else None,'mean_matched_score_error':float(np.mean(score_errors)) if score_errors else None}

if __name__=='__main__':
    root=Path('artifacts/final');load=lambda name:[json.loads(l) for l in (root/(name+'.jsonl')).read_text(encoding='utf-8').splitlines()]
    reference=load('ort-cpu');cases={key:compare(reference,load(key)) for key in ['ort-python-cuda','trt-fp32-cpu','trt-fp16-cpu','trt-fp16-cuda','trt-int8-cpu','trt-int8-cuda']}
    (root/'alignment.json').write_text(json.dumps(cases,indent=2),encoding='utf-8');print(json.dumps(cases,indent=2))
