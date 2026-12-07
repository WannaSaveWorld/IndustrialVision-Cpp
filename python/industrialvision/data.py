import hashlib
import json
from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET
import cv2
import yaml

CLASSES=['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']

def prepare_neu(source, dest, seed=42):
    source,dest=Path(source).resolve(),Path(dest).resolve()
    if source==dest or source in dest.parents: raise ValueError('destination must be outside source')
    images={}
    for p in sorted(source.rglob('*')):
        if p.suffix.lower() in {'.jpg','.png','.bmp','.jpeg'}:
            if p.stem in images: raise ValueError(f'duplicate image stem {p.stem}')
            images[p.stem]=p
    annotations=sorted(source.rglob('*.xml'))
    ids=[p.stem for p in annotations]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate annotation ID')
    if set(images)!=set(ids):raise ValueError(f'image/annotation mismatch: missing annotations {sorted(set(images)-set(ids))[:5]}, missing images {sorted(set(ids)-set(images))[:5]}')
    records=[]
    hashes=set()
    for xml in annotations:
        if xml.stem not in images: raise ValueError(f'missing image: {xml.stem}')
        p=images[xml.stem]; image=cv2.imread(str(p))
        if image is None: raise ValueError(f'corrupt image: {p}')
        h,w=image.shape[:2]; tree=ET.parse(xml).getroot()
        if int(tree.findtext('size/width','0'))!=w or int(tree.findtext('size/height','0'))!=h:
            raise ValueError(f'image/XML dimensions mismatch: {p}')
        digest=hashlib.sha256(image.tobytes()).hexdigest()
        if digest in hashes: raise ValueError(f'duplicate decoded image: {p}')
        hashes.add(digest); labels=[]
        for obj in tree.findall('object'):
            name=obj.findtext('name','').strip()
            if name not in CLASSES: raise ValueError(f'unknown class {name}')
            b=[float(obj.findtext('bndbox/'+k,'nan')) for k in ('xmin','ymin','xmax','ymax')]
            x1,y1,x2,y2=b
            if not (0<=x1<x2<=w and 0<=y1<y2<=h): raise ValueError(f'invalid box {b} in {xml}')
            labels.append([CLASSES.index(name),(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h])
        if not labels: raise ValueError(f'empty annotation {xml}')
        records.append({'id':xml.stem,'source':str(p),'sha256':digest,'labels':labels,'group':labels[0][0]})
    if not records: raise ValueError('no annotated images found')
    if dest.exists() and any(dest.iterdir()): raise ValueError('destination must be empty')
    rng=random.Random(seed)
    for c in sorted({r['group'] for r in records}):
        group=[r for r in records if r['group']==c];rng.shuffle(group)
        n=len(group); ntrain=int(n*.7);nval=int(n*.15)
        for i,r in enumerate(group):r['split']='train' if i<ntrain else 'val' if i<ntrain+nval else 'test'
    for r in records:
        for folder in ('images','labels'):(dest/folder/r['split']).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(r['source'],dest/'images'/r['split']/(r['id']+Path(r['source']).suffix.lower()))
        (dest/'labels'/r['split']/(r['id']+'.txt')).write_text('\n'.join(' '.join(map(str,x)) for x in r['labels'])+'\n')
    (dest/'manifest.json').write_text(json.dumps({'seed':seed,'policy':'70/15/15 per primary class; no official test split claimed; VOC coords treated as continuous boundaries','records':records},indent=2),encoding='utf-8')
    (dest/'dataset.yaml').write_text(yaml.safe_dump({'path':dest.as_posix(),'train':'images/train','val':'images/val','test':'images/test','names':CLASSES}),encoding='utf-8')
    return records
