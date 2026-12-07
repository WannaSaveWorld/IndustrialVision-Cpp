"""Explicit Q/DQ PTQ; quantize Conv only so ranking/box arithmetic stays floating point."""
import json
from pathlib import Path
import cv2
from onnxruntime.quantization import CalibrationDataReader,QuantFormat,QuantType,CalibrationMethod,quantize_static
from industrialvision.model import calibration_images
from industrialvision.geometry import letterbox
import torch

class Reader(CalibrationDataReader):
    def __init__(self):self.images=iter(calibration_images('data/neu',256))
    def get_next(self):
        p=next(self.images,None)
        if p is None:return None
        return {'images':letterbox(cv2.imread(str(p)),320)[0]}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--onnx',default='artifacts/train_e2e/yolo26n/weights/best.onnx');a=p.parse_args()
    quantize_static(a.onnx,'artifacts/models/yolo26n-int8-qdq.onnx',Reader(),
        quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,op_types_to_quantize=['Conv'],extra_options={'ActivationSymmetric':True,'WeightSymmetric':True,'QuantizeBias':False})
    from industrialvision.deploy import build_engine
    build_engine('artifacts/models/yolo26n-int8-qdq.onnx','artifacts/models/yolo26n-int8-qdq.engine','int8','data/neu')
