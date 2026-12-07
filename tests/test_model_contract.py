import numpy as np
import pytest
from industrialvision.model import calibration_images, validate_output

def test_calibration_never_uses_test_split(tmp_path):
    p=tmp_path/'images'/'train';p.mkdir(parents=True)
    (p/'a.jpg').write_bytes(b'x')
    assert calibration_images(tmp_path,1)==[p/'a.jpg']
    with pytest.raises(ValueError):calibration_images(tmp_path,0)

def test_output_contract_rejects_nonfinite_and_raw_outputs():
    with pytest.raises(ValueError):validate_output(np.full((1,300,6),np.nan))
    with pytest.raises(ValueError):validate_output(np.zeros((1,10,2100)))
    validate_output(np.zeros((1,300,6),np.float32))
