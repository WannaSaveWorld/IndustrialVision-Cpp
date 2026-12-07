"""Local SDK assembly from installed official wheels; do not redistribute binaries."""
from pathlib import Path
import pefile,subprocess,shutil
import tensorrt_libs,onnxruntime,torch
R=Path(__file__).resolve().parents[1]
trt=Path(next(iter(tensorrt_libs.__path__)))
ort=R/'.tools/ort/bin'
for src,dest,name in [(trt/'nvinfer_10.dll',R/'.tools/trt','nvinfer_10'),(ort/'onnxruntime.dll',R/'.tools/ort','onnxruntime')]:
    pe=pefile.PE(str(src));exports=[e.name.decode() for e in pe.DIRECTORY_ENTRY_EXPORT.symbols if e.name]
    (dest/'lib').mkdir(parents=True,exist_ok=True)
    deffile=dest/'lib'/(name+'.def');deffile.write_text('LIBRARY '+src.name+'\nEXPORTS\n'+'\n'.join(exports))
    subprocess.run(['lib.exe','/nologo','/machine:x64','/def:'+str(deffile),'/out:'+str(dest/'lib'/(name+'.lib'))],check=True)
# A launcher script supplies the real runtime DLL paths; no DLL copies or global PATH changes.
paths=[trt,ort,Path(torch.__file__).parent/'lib',R/'.tools/native/Library/bin',R/'.tools/cuda/Library/bin']
(R/'work/runtime-path.txt').write_text(';'.join(map(str,paths)),encoding='utf-8')
