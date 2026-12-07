from pathlib import Path
import pytest
from industrialvision.quantization import write_provenance,verify_provenance

def test_qdq_provenance_is_bound_to_model_and_training_content(tmp_path):
    train=tmp_path/'dataset/images/train';train.mkdir(parents=True)
    image=train/'a.jpg';image.write_bytes(b'image')
    source=tmp_path/'source.onnx';source.write_bytes(b'float model')
    qdq=tmp_path/'int8.onnx';qdq.write_bytes(b'quantized model')
    write_provenance(source,qdq,[image],tmp_path/'dataset',320,'MinMax')
    assert verify_provenance(qdq,tmp_path/'dataset')['method']=='MinMax'
    image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='calibration'):verify_provenance(qdq,tmp_path/'dataset')
    image.write_bytes(b'image');qdq.write_bytes(b'changed graph')
    with pytest.raises(ValueError,match='graph'):verify_provenance(qdq,tmp_path/'dataset')

def test_qdq_cannot_claim_unknown_or_test_calibration(tmp_path):
    qdq=tmp_path/'int8.onnx';qdq.write_bytes(b'model')
    with pytest.raises(ValueError,match='provenance'):verify_provenance(qdq,tmp_path)
    image=tmp_path/'images/test/a.jpg';image.parent.mkdir(parents=True);image.write_bytes(b'x')
    with pytest.raises(ValueError,match='training'):write_provenance(qdq,qdq,[image],tmp_path,320,'MinMax')
