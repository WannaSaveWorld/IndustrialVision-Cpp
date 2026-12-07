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
