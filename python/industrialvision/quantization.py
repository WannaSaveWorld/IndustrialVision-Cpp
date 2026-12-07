"""Bind calibration observations to the resulting graph, not a later dataset selection."""
from pathlib import Path
import hashlib,json

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_provenance(source,quantized,images,dataset,size,method):
    root=Path(dataset).resolve();train=root/'images/train';records=[]
    for image in images:
        p=Path(image).resolve()
        if train not in p.parents:raise ValueError('calibration must use training images')
        records.append({'path':p.relative_to(root).as_posix(),'sha256':sha(p)})
    if not records:raise ValueError('empty calibration provenance')
    data={'source_onnx_sha256':sha(source),'qdq_sha256':sha(quantized),'method':method,'split':'train',
          'preprocessing':{'size':size,'color':'RGB','range':[0,1],'padding':114,'layout':'NCHW','resize':'OpenCV INTER_LINEAR uint8'},'images':records}
    Path(str(quantized)+'.calibration.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    return data

def verify_provenance(quantized,dataset):
    sidecar=Path(str(quantized)+'.calibration.json')
    if not sidecar.exists():raise ValueError('QDQ calibration provenance is missing')
    data=json.loads(sidecar.read_text(encoding='utf-8'))
    if data.get('qdq_sha256')!=sha(quantized):raise ValueError('QDQ graph hash mismatch')
    root=Path(dataset).resolve();train=root/'images/train'
    if data.get('split')!='train' or not data.get('images'):raise ValueError('invalid calibration provenance')
    for row in data['images']:
        p=(root/row['path']).resolve()
        if train not in p.parents or not p.is_file() or sha(p)!=row['sha256']:raise ValueError('calibration training image mismatch')
    return data
