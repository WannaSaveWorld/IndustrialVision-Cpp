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

def test_high_confidence_detection_claims_target_before_low_confidence_duplicate(tmp_path):
    (tmp_path/'images/test').mkdir(parents=True);(tmp_path/'labels/test').mkdir(parents=True)
    (tmp_path/'images/test/a.jpg').touch();(tmp_path/'labels/test/a.txt').write_text('0 0.5 0.5 0.5 0.5\n')
    p=tmp_path/'pred.jsonl'
    # The low-confidence duplicate has greater IoU, but must not steal the target for AP50.
    p.write_text(json.dumps({'id':'a','width':100,'height':100,'detections':[[24,24,76,76,.9,0],[25,25,75,75,.1,0]]})+'\n')
    assert evaluate_jsonl(p,tmp_path)['mAP50']>.99
