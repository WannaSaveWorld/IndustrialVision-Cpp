import json
import subprocess
from pathlib import Path
import numpy as np
import pytest
from industrialvision.geometry import letterbox,decode
from industrialvision.native import native_environment,native_executable

def test_border_clipping_does_not_create_negative_area():
    _,t=letterbox(np.zeros((1,9,3),np.uint8),32)
    assert decode(np.array([[[-50,-50,-10,-10,.8,0]]]),t,.25)==[]

def test_rejects_confidence_nan():
    _,t=letterbox(np.zeros((2,2,3),np.uint8),32)
    with pytest.raises(ValueError):decode(np.zeros((1,300,6)),t,float('nan'))

def test_native_empty_directory_is_rejected(tmp_path):
    exe=Path('build/industrialvision.exe')
    if not exe.exists():pytest.skip('native build required')
    # No model load needed: invalid input should be rejected before inference starts.
    r=subprocess.run([native_executable(Path.cwd()),'--model','missing.engine','--input',str(tmp_path)],env=native_environment(Path.cwd()),capture_output=True,timeout=15)
    assert r.returncode==1
    assert b'no input images' in r.stderr

def test_native_reader_error_cancels_async_pipeline(tmp_path):
    model=Path('artifacts/models/yolo26n-fp16.engine')
    if not model.exists() or not Path('build/industrialvision.exe').exists():pytest.skip('native GPU integration artifacts required')
    import cv2
    cv2.imwrite(str(tmp_path/'a.jpg'),np.zeros((20,30,3),np.uint8))
    (tmp_path/'b.jpg').write_bytes(b'corrupt image')
    command=[native_executable(Path.cwd()),'--model',str(model),'--input',str(tmp_path),'--output',str(tmp_path/'out.jsonl'),'--backend','trt','--mode','async','--preprocess','cuda','--warmup','1']
    r=subprocess.run(command,env=native_environment(Path.cwd()),capture_output=True,timeout=20)
    assert r.returncode==1
    assert b'corrupt image' in r.stderr
