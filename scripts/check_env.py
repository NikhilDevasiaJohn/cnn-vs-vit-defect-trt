"""Sanity-check the environment: GPU, PyTorch, detectors, compression libs, ONNX and TensorRT.

Run:  python scripts/check_env.py
"""

import tempfile
from pathlib import Path

import torch


def section(title: str) -> None:
    print(f"\n== {title}")


section("PyTorch / GPU")
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())
assert torch.cuda.is_available(), "CUDA not available to PyTorch"
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | sm_{props.major}{props.minor} | {props.total_memory / 2**30:.1f} GiB")
x = torch.randn(1024, 1024, device="cuda")
print("matmul fp32 OK:", tuple((x @ x).shape), "| fp16 OK:", (x.half() @ x.half()).dtype)

section("Detectors")
import ultralytics
from ultralytics import YOLO

print("ultralytics", ultralytics.__version__)
yolo = YOLO("yolo26n.yaml")  # build from config, no weight download
n_params = sum(p.numel() for p in yolo.model.parameters())
print(f"YOLO26n built from yaml: {n_params / 1e6:.2f} M params")

import rfdetr

print("rfdetr", getattr(rfdetr, "__version__", "imported"))

section("Compression")
import modelopt
import torch_pruning

print("nvidia-modelopt", modelopt.__version__, "| torch-pruning", torch_pruning.__version__)

section("ONNX export + ONNX Runtime parity")
import numpy as np
import onnx
import onnxruntime as ort

model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(16, 8, 3, padding=1)
).eval()
dummy = torch.randn(1, 3, 64, 64)
tmp = Path(tempfile.mkdtemp())
onnx_path = tmp / "tiny.onnx"
torch.onnx.export(model, dummy, onnx_path, input_names=["images"], output_names=["out"], opset_version=17, dynamo=False)
onnx.checker.check_model(onnx.load(onnx_path))
ref = model(dummy).detach().numpy()
ort_out = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"images": dummy.numpy()})[0]
print("onnx", onnx.__version__, "| onnxruntime", ort.__version__, "| max abs diff", float(np.abs(ref - ort_out).max()))

section("TensorRT engine build + inference")
# TensorRT 11 networks are strongly typed: there are no FP16/INT8 builder flags.
# Precision comes from the ONNX graph itself (an FP16 model -> FP16 engine;
# INT8 needs explicit Q/DQ nodes, e.g. inserted by NVIDIA ModelOpt).
import tensorrt as trt

print("tensorrt", trt.__version__)
fp16_path = tmp / "tiny_fp16.onnx"
torch.onnx.export(model.half().cuda(), dummy.half().cuda(), fp16_path, input_names=["images"], output_names=["out"], opset_version=17, dynamo=False)

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
parser = trt.OnnxParser(network, logger)
assert parser.parse(fp16_path.read_bytes()), [parser.get_error(i) for i in range(parser.num_errors)]
config = builder.create_builder_config()
engine_bytes = builder.build_serialized_network(network, config)
assert engine_bytes is not None, "TensorRT engine build failed"
engine = trt.Runtime(logger).deserialize_cuda_engine(engine_bytes)
context = engine.create_execution_context()

inp = dummy.half().cuda().contiguous()
out = torch.empty(tuple(engine.get_tensor_shape("out")), device="cuda", dtype=torch.float16)
context.set_tensor_address("images", inp.data_ptr())
context.set_tensor_address("out", out.data_ptr())
stream = torch.cuda.Stream()  # non-default stream: avoids extra syncs inside enqueueV3
torch.cuda.current_stream().synchronize()
assert context.execute_async_v3(stream.cuda_stream)
stream.synchronize()
diff = float((out.float().cpu() - torch.from_numpy(ref)).abs().max())
print(f"FP16 engine: {engine_bytes.nbytes / 1024:.0f} KiB | max abs diff vs FP32 PyTorch {diff:.4f}")

print("\nAll checks passed.")
