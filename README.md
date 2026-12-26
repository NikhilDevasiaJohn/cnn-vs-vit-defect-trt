# cnn-vs-vit-defect-trt

Reference-based PCB defect detection with **YOLO26** (CNN) and **RF-DETR** (vision transformer), taken all the way
from training to a compressed **TensorRT** engine running in **C++/CUDA**, plus a side-by-side study of how each
architecture responds to pruning and INT8 quantization.

> **Status:** work in progress. Environment is set up and verified; data pipeline and models are next.
> Results tables below are placeholders until the experiments are run.

## Idea

A defect is anything that differs between a **reference (template) image** and the **image under inspection** —
but scanner noise, lighting and small misalignments must be ignored. Following
[Haik et al., *A Novel Inspection System for Variable Data Printing Using Deep Learning* (WACV 2020)](https://arxiv.org/abs/2001.04325),
the two images are fused before detection:

- **Pseudo-color fusion (early):** template → R and B channels, inspected image → G channel. Matching regions look
  gray; differences show up green or magenta. Any standard 3-channel detector (and its pretrained weights) can be used.
- **Siamese fusion (middle):** each image goes through a shared-weight backbone; feature maps are joined mid-network
  before the detection head. This is the paper's CD-SSD idea, applied here to YOLO26 (**CD-YOLO26**).

## Pipeline

```mermaid
flowchart LR
    A[Template + inspected image] --> B[Fusion<br/>pseudo-color / Siamese]
    B --> C[Train<br/>YOLO26 · RF-DETR]
    C --> D[Structured pruning<br/>+ fine-tune]
    D --> E[Quantization<br/>FP16 · INT8 PTQ · INT8 QAT]
    E --> F[ONNX export<br/>+ parity check]
    F --> G[TensorRT engine]
    G --> H[C++ inference<br/>CUDA preprocessing]
```

## Plan

| Phase | Work |
|---|---|
| 1. Data | DeepPCB loader, pseudo-color fusion, YOLO/COCO conversion |
| 2. YOLO26 | Baselines (test image only, 6-channel concat), pseudo-color YOLO26, CD-YOLO26 |
| 3. Compression | Torch-Pruning structured pruning sweep; FP16, INT8 PTQ and QAT with NVIDIA ModelOpt |
| 4. Deployment | ONNX export, TensorRT engines, C++ inference with a CUDA preprocessing kernel, benchmarks |
| 5. RF-DETR | Same pipeline on a transformer: head/MLP pruning, mixed-precision INT8, deformable-attention export |
| 6. Results | CNN vs ViT comparison at every stage: mAP, latency, model size, FPS |

## Results

_To be filled in as experiments complete._

| Model | Stage | mAP@0.33 | Latency (ms) | Size (MB) |
|---|---|---|---|---|
| YOLO26 (pseudo-color) | FP32 | – | – | – |
| CD-YOLO26 | FP32 | – | – | – |
| RF-DETR (pseudo-color) | FP32 | – | – | – |

## Dataset

[DeepPCB](https://github.com/tangsanli5201/DeepPCB): 1,500 aligned template/test image pairs (640×640) with
bounding boxes for 6 defect types (open, short, mousebite, spur, spurious copper, pin hole). The dataset is for
research use only and is not included in this repo; download it into `data/`:

```bash
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB
```

## Setup

Tested on Ubuntu with an NVIDIA GTX 1660 Ti (Turing, sm_75, 6 GB), driver 595, CUDA 13.

```bash
conda create -n cnn-vs-vit-trt python=3.12 -y
conda activate cnn-vs-vit-trt
pip install uv
uv pip install -r requirements.txt --torch-backend cu130   # or requirements.lock.txt for exact versions
python scripts/check_env.py                                # checks GPU, PyTorch, ONNX and a TensorRT build
```

Key versions: PyTorch 2.14 (cu130), Ultralytics 8.4 (YOLO26), RF-DETR 1.13, TensorRT 11.5, NVIDIA ModelOpt 0.49,
Torch-Pruning 1.6.

**Note on TensorRT 11:** networks are strongly typed, so there are no FP16/INT8 builder flags. Engine precision
comes from the ONNX graph: export an FP16 model for FP16, and insert explicit Q/DQ nodes (via ModelOpt) for INT8.

## Repository layout

```
train/      dataset loading, fusion, model definitions, training
compress/   pruning and quantization (PTQ / QAT)
export/     ONNX export and PyTorch-vs-ONNX parity checks
cpp/        TensorRT engine build, CUDA preprocessing, C++ inference and benchmarks
results/    tables, plots and sample detections
scripts/    utilities (environment check)
data/       datasets (git-ignored)
```

## License

[AGPL-3.0](LICENSE). This project builds on Ultralytics YOLO, which is AGPL-3.0.
