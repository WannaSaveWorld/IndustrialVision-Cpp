"""Fetch the experiment's third-party dataset; never redistribute it in the repo."""
import concurrent.futures as cf
import hashlib,json
from pathlib import Path,PurePosixPath
import requests

REPO='KeenForgeAI/NEU-DET-corrected'
def main():
    r=requests.get(f'https://huggingface.co/api/datasets/{REPO}',timeout=30);r.raise_for_status();revision=r.json()['sha']
    root=Path('data/raw/NEU-DET-corrected').resolve();root.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}?recursive=true&limit=1000';files=[]
    while url:
        r=requests.get(url,timeout=30);r.raise_for_status()
        files.extend(x['path'] for x in r.json() if x['type']=='file' and (x['path'].startswith(('images/','annotations/')) or x['path'] in ('README.md','LICENSE')))
        url=r.links.get('next',{}).get('url')
    def fetch(name):
        path=root/name
        if root not in path.resolve().parents:raise ValueError('unsafe dataset path')
        r=requests.get(f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{name}',timeout=(10,90));r.raise_for_status()
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(r.content)
        return {'path':name,'sha256':hashlib.sha256(r.content).hexdigest()}
    with cf.ThreadPoolExecutor(max_workers=8) as pool:records=list(pool.map(fetch,files))
    (root.parent/'source.json').write_text(json.dumps({'repository':REPO,'revision':revision,'files':records},indent=2),encoding='utf-8')
    print('downloaded',len(records),'files at',revision)
if __name__=='__main__':main()
