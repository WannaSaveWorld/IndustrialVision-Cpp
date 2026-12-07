"""Raw TensorRT plans (without Ultralytics metadata prefix), and train-only PTQ."""
from pathlib import Path
import hashlib
import json
import onnx as onnxlib
from .quantization import verify_provenance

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
    provenance=None
    if precision in {'fp16','int8'}:config.set_flag(trt.BuilderFlag.FP16)
    if precision=='int8':
        if not explicit or not dataset:raise ValueError('INT8 requires an explicit QDQ graph and its calibration provenance')
        provenance=verify_provenance(source,dataset)
        if provenance['preprocessing']['size']!=shape[2]:raise ValueError('calibration input size mismatch')
    elif explicit:raise ValueError('QDQ graph must be labeled int8, not floating-point precision')
    serialized=builder.build_serialized_network(network,config)
    if serialized is None:raise RuntimeError(f'TensorRT failed to build {precision}')
    dest.write_bytes(bytes(serialized))
    with trt.Runtime(logger) as runtime:
        engine=runtime.deserialize_cuda_engine(serialized)
        inspector=engine.create_engine_inspector();layers=inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    dest.with_suffix('.layers.json').write_text(layers,encoding='utf-8')
    metadata={'precision_request':precision,'explicit_qdq':explicit,'onnx_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'engine_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
              'tensorrt':trt.__version__,'gpu':torch.cuda.get_device_name(0),'shape':shape,'calibration_provenance':provenance,
              'note':'Precision is a builder request, not proof all layers run in requested precision; inspect layers. FP32 reference has TF32 disabled.'}
    dest.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return dest
