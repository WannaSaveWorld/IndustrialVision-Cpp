import json
import pytest
from industrialvision.evaluate import evaluate_jsonl

def test_perfect_prediction_and_missing_frame(tmp_path):
    (tmp_path/'images/test').mkdir(parents=True);(tmp_path/'labels/test').mkdir(parents=True)
    (tmp_path/'images/test/a.jpg').touch();(tmp_path/'labels/test/a.txt').write_text('0 0.5 0.5 0.5 0.5\n')
    p=tmp_path/'pred.jsonl';p.write_text(json.dumps({'id':'a','width':100,'height':100,'detections':[[25,25,75,75,.9,0]]})+'\n')
    assert evaluate_jsonl(p,tmp_path)['mAP50']>.99
    p.write_text('')
    with pytest.raises(ValueError,match='exactly once'):evaluate_jsonl(p,tmp_path)
