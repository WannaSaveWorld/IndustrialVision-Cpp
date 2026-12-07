from pathlib import Path
import json
import cv2
import numpy as np
import pytest
from industrialvision.data import prepare_neu

def fixture(root):
    (root/'images').mkdir(parents=True)
    (root/'annotations').mkdir()
    for i in range(20):
        image=np.full((20,30,3),i,np.uint8)
        cv2.imwrite(str(root/'images'/f'scratches_{i}.jpg'),image)
        (root/'annotations'/f'scratches_{i}.xml').write_text('<annotation><size><width>30</width><height>20</height></size><object><name>scratches</name><bndbox><xmin>3</xmin><ymin>2</ymin><xmax>15</xmax><ymax>10</ymax></bndbox></object></annotation>')

def test_split_is_disjoint_reproducible_and_preserves_labels(tmp_path):
    fixture(tmp_path/'raw')
    a=prepare_neu(tmp_path/'raw',tmp_path/'a',42)
    b=prepare_neu(tmp_path/'raw',tmp_path/'b',42)
    assert [(x['id'],x['split']) for x in a] == [(x['id'],x['split']) for x in b]
    assert {x['split'] for x in a} == {'train','val','test'}
    assert len({x['sha256'] for x in a}) == 20
    txt=(tmp_path/'a'/'labels'/a[0]['split']/(a[0]['id']+'.txt')).read_text()
    assert txt.split()[0] == '5'

def test_unknown_class_fails(tmp_path):
    fixture(tmp_path/'raw')
    p=tmp_path/'raw/annotations/scratches_0.xml'
    p.write_text(p.read_text().replace('scratches','mystery'))
    with pytest.raises(ValueError,match='class'):prepare_neu(tmp_path/'raw',tmp_path/'out',42)

def test_orphan_image_is_not_silently_omitted(tmp_path):
    fixture(tmp_path/'raw')
    (tmp_path/'raw/annotations/scratches_0.xml').unlink()
    with pytest.raises(ValueError,match='annotation'):prepare_neu(tmp_path/'raw',tmp_path/'out',42)
