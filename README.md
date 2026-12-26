# YOLOv10-N Reproduction

Re-implementation of the YOLOv10 building blocks (`SCDown`, `CIB`, `C2fCIB`, `PSA`, `v10Detect`) on top of the
official [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) training pipeline, plus a 500-epoch training run of
YOLOv10-N on a 5,000-image subset of COCO train2017.

## Results

Validation on the full COCO val2017 (5,000 images, 36,335 boxes):

| Run | Train images | Epochs | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Official YOLOv10-N (`yolov10/logs/yolov10n.csv`) | 118,287 | 500 | 0.522 | 0.405 | 0.538 | 0.385 |
| **This repo, best (epoch 355)** | 5,000 | 500 | 0.350 | 0.260 | **0.237** | **0.149** |
| This repo, final (epoch 500) | 5,000 | 500 | 0.360 | 0.252 | 0.233 | 0.145 |
| Earlier Kaggle run (`yolov10_kaggle.ipynb`) | 5,000 | 50 | 0.230 | 0.155 | 0.116 | 0.071 |

The gap to the paper comes from training data size (5k vs 118k images): mAP plateaus around epoch 300 and the
model starts to overfit (training loss keeps falling while validation loss rises).

### Implementation correctness

The re-implemented modules are numerically identical to the official code:

- Official `yolov10n.pt` weights load into the re-implemented model with `strict=True` (2,775,520 parameters).
- Inference outputs match the repo's modules exactly (max difference 0.0); all six loss terms match.
- COCO val2017 with the official weights: **0.384 mAP50-95** with these modules and with the repo's modules
  (byte-identical `predictions.json`).
- The COCO→YOLO label conversion matches the official COCO labels on all 5,000 val images.

### Checks on the trained model

Notebook section 11; numbers saved in `results/yolov10n_5k_500ep_3090/checks.json`.

**COCO AP (pycocotools, val2017): NMS-free one-to-one head vs one-to-many head + NMS**

| Model | NMS-free (YOLOv10 default) | One-to-many + NMS | NMS-free cost |
|---|---|---|---|
| Trained `best.pt` (5k images) | 0.150 AP50-95 / 0.239 AP50 | 0.160 / 0.255 | −1.0 AP |
| Official `yolov10n.pt` (118k images) | 0.384 / 0.536 | 0.394 / 0.550 | −1.0 AP |

The trained model shows the same small accuracy cost for dropping NMS as the official model, so the dual-assignment
training (one-to-many + one-to-one heads) behaves as in the original.

**Latency** (RTX 3090, batch 1, FP16, PyTorch eager, 200 val images, best of 3): NMS-free 6.16 ms/image vs
one-to-many + NMS 6.51 ms/image (NMS ≈ 0.65 ms), the same as the official model (6.15 vs 6.53 ms). At this model size, eager PyTorch time is dominated by Python/kernel-launch overhead;
the paper's latencies are measured with TensorRT.

**ONNX export:** `best.pt` exports to an end-to-end NMS-free ONNX model (9 MB, output `[1, 300, 6]` =
x1, y1, x2, y2, score, class). ONNX Runtime matches PyTorch within 0.0002 px (boxes) and 1e-5 (scores), with
identical labels.

## Ablation study

Notebook section 12. The paper (Sec. 4.3) ablates mostly on YOLOv10-S/M with components added cumulatively; here the
effects large enough to measure on a 5k subset were trained, and the efficiency components were measured without
training.

**Trained variants** (500 epochs each, same data and recipe as the main run, which is the reference; COCO val2017,
pycocotools, `best.pt`):

| Variant | AP50-95 | AP50 | Δ vs full | Paper (YOLOv10-S) |
|---|---|---|---|---|
| Full (dual assignment + PSA) | **0.1499** | 0.2385 | — | 44.3 |
| One-to-one only (NMS-free) | 0.1479 | 0.2359 | −0.2 | 43.4 (−0.9), Table 3 |
| One-to-many only (+ NMS) | 0.1604 | 0.2556 | **+1.05** | 44.9 (+0.6), Table 3 |
| No PSA | 0.1489 | 0.2369 | −0.1 | −1.4, Table 10 |

All three effects have the same sign as in the paper. Only the one-to-many + NMS gain is clearly larger than plausible
run-to-run noise; the one-to-one-only and no-PSA gaps are much smaller than in the paper and within the noise of
single runs, so on their own they do not confirm those effects — likely a consequence of training on 5k images.

**Efficiency chain** (no training; deploy model = one-to-one head only, fused):

| Model (cumulative) | Params (M) | GFLOPs | Latency (ms) | Paper YOLOv10-S (Table 5/10) |
|---|---|---|---|---|
| Base: YOLOv8 cls head, Conv downsampling, C2f, no PSA | 3.15 | 8.7 | 1.27 | 11.2M / 28.6G |
| + lightweight cls head | 2.72 | 7.0 | 1.20 | 9.9M / 23.5G |
| + SCDown | 2.26 | 6.7 | 1.20 | 8.0M / 22.2G |
| + CIB | 2.04 | 6.5 | 1.20 | 6.2M / 20.8G |
| + large-kernel conv | 2.05 | 6.5 | 1.21 | — |
| + PSA = **YOLOv10-N** | **2.30** | **6.7** | **1.27** | 7.2M / 21.6G (paper YOLOv10-N: 2.3M / 6.7G) |

Latency: idle RTX 3090, FP16, batch 1, 640×640, CUDA-graph replay (removes Python/launch overhead); two runs agree
within 0.01 ms. It is almost flat: the FLOP reductions save only 0.07 ms and PSA adds 0.06 ms, because at N scale a
3090 is far from compute-bound. The paper's latencies (TensorRT FP16 on a T4) are not directly comparable.

Ablation implementation: `yolov10_repro.py` adds a `Skip` (identity) layer, a one-to-many + NMS validator, a loss with
adjustable one-to-many / one-to-one weights, and a switch that lets the one-to-one branch train the backbone (needed
for one-to-one-only training). The full model's behaviour is unchanged. Runs used batch 64 and 4 dataloader workers
(RAM limit); `o2o_only` was resumed once from its epoch-68 checkpoint after an out-of-memory kill.

## Anchor-point feature similarity (paper Fig. 4)

Notebook section 13. For each anchor point, the average cosine similarity of its features with those of all other
anchor points, averaged over COCO val2017 (5,000 images, letterboxed to 640×640). Features are the neck outputs fed
to the detection head; the paper does not name its layer, and its map is ≈40×40, so P4 is the main figure.

![P4 similarity maps](results/feature_similarity/fig4_p4.png)

| Model | P3 | P4 | P5 |
|---|---|---|---|
| Official YOLOv10-N (118k images) | 0.824 | 0.286 | 0.184 |
| Ours: full / o2o_only / o2m_only / no_psa (5k) | 0.307 / 0.404 / 0.344 / 0.324 | 0.230 / 0.232 / 0.244 / 0.245 | 0.251 / 0.222 / 0.253 / 0.267 |

The official model's P4 map has the same spatial pattern as the paper's N panel (lower in the centre, high band near
the bottom where letterbox padding sits), but lower values (≈0.29 vs ≈0.40–0.48), so the paper probably used another
layer or preprocessing. The 5k-image models differ from the official one in both directions (lower at P3/P4, higher at
P5); with 24× less training data this reflects less developed features, not the model-size effect the paper describes.

## Repository layout

| Path | Contents |
|---|---|
| `yolov10.ipynb` | Main notebook: modules, correctness test, dataset preparation, training launch, monitoring, results, checks on the trained model, ablation study, anchor-point feature similarity |
| `yolov10_kaggle.ipynb` | Original Kaggle (Tesla T4) version with its outputs, kept for reference |
| `work_v10/yolov10_repro.py` | The re-implemented YOLOv10 modules + `register()` (generated by the notebook) |
| `work_v10/yolov10n_custom.yaml` | YOLOv10-N model definition |
| `work_v10/train_v10.py` | Training script (`--variant` for ablations, `--batch`, `--workers`, `--smoke` 1-epoch test, `--resume`) |
| `work_v10/ablations/*.yaml`, `work_v10/run_ablations.sh` | Ablation model definitions and the sequential training queue |
| `results/ablations/<variant>/` | Ablation runs: `results.csv`, `args.yaml`, training/PR/F1/P/R curves, confusion matrices, val predictions, `weights/best.pt` |
| `results/ablation_accuracy.csv`, `results/ablation_efficiency.csv` | Ablation result tables |
| `results/feature_similarity/` | Anchor-point similarity maps (`.npz`), means (`.csv`) and figures |
| `work_v10/coco_5k.yaml`, `work_v10/train_5k.txt` | Dataset config and the 5,000 selected train2017 file names |
| `results/yolov10n_5k_500ep_3090/` | `results.csv`, `args.yaml`, curves, confusion matrix, val predictions, training-batch samples (mosaic), `weights/best.pt` (epoch 355), `weights/last.pt` (epoch 500), `checks.json` |
| `yolov10/` | Git submodule: THU-MIG/yolov10 pinned at the commit used (`453c6e3`) |
| `work/inspect_v10.py` | Helper that prints per-layer parameter counts of a checkpoint |

## Training setup

- **Model:** YOLOv10-N (`yolov10n.yaml` scale n), trained from scratch.
- **Data:** 5,000 COCO train2017 images selected with `random.seed(42)`, at least 50 images per class (minimum 56);
  validation on all of val2017.
- **Recipe:** official YOLOv10 hyper-parameters — SGD, lr0 0.01 → lrf 0.01 (linear), momentum 0.9, weight decay 5e-4,
  3 warm-up epochs (warmup_bias_lr 0.0), mosaic closed for the last 10 epochs, AMP, 640 px, 500 epochs,
  `patience=500`. Batch 64 (official: 256 on 8 GPUs).
- **Hardware:** one NVIDIA RTX 3090 (24 GB); 500 epochs took 6.2 h.
- **Environment:** Python 3.9, torch 2.0.1 + cu118 (the versions pinned in `yolov10/requirements.txt`).

## How to run

```bash
git clone --recurse-submodules <this repo>
cd YOLOv10-Reproduction
conda create -n yolov10 python=3.9 -y && conda activate yolov10
pip install -r yolov10/requirements.txt && pip install -e yolov10
pip install ipykernel && python -m ipykernel install --user --name yolov10
```

Open `yolov10.ipynb` with the `yolov10` kernel and edit the paths in section 1 (`REPO`, `WORK`, `DATA`, `RUNS`,
`ANN`). The notebook expects the COCO 2017 annotation files locally; it downloads the selected images itself.
In this run, images and training outputs were stored on a remote server mounted with `sshfs`; any local
directory works instead.

The correctness test (section 5) also needs the official `yolov10n.pt`
([release page](https://github.com/THU-MIG/yolov10/releases)) inside `yolov10/` and a full COCO val2017 dataset
config (`yolov10/coco_local.yaml`, not included).
