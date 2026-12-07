"""Raw TensorRT plans (without Ultralytics metadata prefix), and train-only PTQ."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
import onnx as onnxlib
from .geometry import letterbox
from .model import calibration_images

def build_engine(onnx, dest, precision='fp16', dataset=None, calibration_count=256):
    import torch
    import tensorrt as trt
    if precision not in {'fp32','fp16','int8'}:raise ValueError('invalid precision')
    source=Path(onnx);dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger);network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser=trt.OnnxParser(network,logger)
    if not parser.parse(source.read_bytes()):raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    shape=tuple(network.get_input(0).shape)
    if len(shape)!=4 or shape[:2]!=(1,3) or shape[2]!=shape[3] or shape[2]<1:raise ValueError('fixed [1,3,S,S] required')
    config=builder.create_builder_config();config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1<<30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    explicit=any(n.op_type=='QuantizeLinear' for n in onnxlib.load(str(source)).graph.node)
    chosen=[]
    if precision in {'fp16','int8'}:config.set_flag(trt.BuilderFlag.FP16)
    if precision=='int8' and explicit:
        if not dataset:raise ValueError('INT8 requires a training dataset')
        chosen=calibration_images(dataset,calibration_count)
    elif precision=='int8':
        if not dataset:raise ValueError('INT8 requires a training dataset')
        chosen=calibration_images(dataset,calibration_count)
        class Calibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self):
                super().__init__();self.index=0;self.tensor=torch.empty(shape,device='cuda',dtype=torch.float32)
            def get_batch_size(self):return 1
            def get_batch(self,names):
                if self.index==len(chosen):return None
                image=cv2.imread(str(chosen[self.index]));self.index+=1
                if image is None:raise ValueError('corrupt calibration image')
                arr,_=letterbox(image,shape[2]);self.tensor.copy_(torch.from_numpy(arr));torch.cuda.synchronize()
                return [self.tensor.data_ptr()]
            def read_calibration_cache(self):return None
            def write_calibration_cache(self,cache):dest.with_suffix('.calibration.cache').write_bytes(cache)
        calibrator=Calibrator();config.set_flag(trt.BuilderFlag.INT8);config.int8_calibrator=calibrator
    serialized=builder.build_serialized_network(network,config)
    if serialized is None:raise RuntimeError(f'TensorRT failed to build {precision}')
    dest.write_bytes(bytes(serialized))
    with trt.Runtime(logger) as runtime:
        engine=runtime.deserialize_cuda_engine(serialized)
        inspector=engine.create_engine_inspector();layers=inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    dest.with_suffix('.layers.json').write_text(layers,encoding='utf-8')
    metadata={'precision_request':precision,'explicit_qdq':explicit,'onnx_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'engine_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
              'tensorrt':trt.__version__,'gpu':torch.cuda.get_device_name(0),'shape':shape,'calibration_split':'train' if chosen else None,
              'calibration_images':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in chosen],
              'note':'Precision is a builder request, not proof all layers run in requested precision; inspect layers. FP32 reference has TF32 disabled.'}
    dest.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return dest
