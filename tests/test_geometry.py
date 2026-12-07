import numpy as np
import pytest
from industrialvision.geometry import letterbox, decode

def test_letterbox_rgb_and_padding():
    image = np.zeros((2, 4, 3), np.uint8)
    image[:] = (10, 20, 30)
    tensor, meta = letterbox(image, 4)
    assert tensor.shape == (1, 3, 4, 4)
    np.testing.assert_allclose(tensor[0, :, 1, 1], np.array([30, 20, 10])/255)
    np.testing.assert_allclose(tensor[0, :, 0, 0], 114/255)
    assert meta.pad_y == 1

def test_decode_restores_boxes_and_filters_invalid():
    _, meta = letterbox(np.zeros((100, 200, 3),np.uint8), 400)
    out = np.array([[[20,120,100,180,.8,2], [0,0,1,1,.01,0], [0,0,np.nan,1,.9,0]]],np.float32)
    boxes = decode(out, meta, .25)
    assert len(boxes) == 1
    np.testing.assert_allclose(boxes[0][:4], [10,10,50,40])
    assert boxes[0][5] == 2

def test_rejects_raw_head_output():
    _, meta = letterbox(np.zeros((2,2,3),np.uint8), 32)
    with pytest.raises(ValueError, match='end-to-end'):
        decode(np.zeros((1,10,100),np.float32),meta,.25)

def test_invalid_image_and_odd_padding():
    with pytest.raises(ValueError): letterbox(np.zeros((0,2,3),np.uint8),32)
    _, m = letterbox(np.zeros((3,7,3),np.uint8),32)
    assert m.resized_h == 14 and m.pad_y == 9
