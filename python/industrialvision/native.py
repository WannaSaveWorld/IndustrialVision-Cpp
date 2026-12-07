import os
from pathlib import Path

def native_environment(root):
    env=os.environ.copy();paths=Path(root)/'work/runtime-path.txt'
    if os.name=='nt' and paths.exists():env['PATH']=paths.read_text(encoding='utf-8').strip()+';'+env.get('PATH','')
    return env

def native_executable(root):
    root=Path(root)
    name='industrialvision.exe' if os.name=='nt' else 'industrialvision'
    for p in [root/'build'/name,root/'build/Release'/name]:
        if p.is_file():return str(p.resolve())
    raise FileNotFoundError('native executable missing: build the CMake project first')
