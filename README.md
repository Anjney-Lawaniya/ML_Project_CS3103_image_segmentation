# Dynamic Spatial Routing for Compute-Efficient Satellite Road Extraction via Parameter-Free Shannon Entropy Gating

**Anjney Lawaniya** (2402CS11) | CS3103 Machine Learning Project, IIT Patna | IMPACT research group

This repository asks whether a segmentation network can decide where to spend compute instead of spending it everywhere. Roads cover 4.8% of the pixels in the Massachusetts Roads tiles, so a dense decoder does most of its work on background. Phase 1 gates a U-Net decoder with parameter-free Shannon entropy and cuts decoder FLOPs by 60.39%, but it runs into the 3x3 receptive-field halo and into the fact that a GPU does not speed up scattered kernels. Phase 2 moves the same idea into a ViT, where confident tokens are physically removed from the sequence with zero-sync slicing and Last-Layer Fusion restores the dense map, which turns the FLOP saving into a measured 1.26x to 1.50x speedup.

## Headline Results

Held-out test set, 167 tiles, `SEED = 67`. Phase 1 rows are reference values from the Phase 1 report; Phase 2 rows are read from `results/*_test_results.json`. Latency is milliseconds per image on CUDA with AMP, measured over the real test tiles at each batch size.

| Model | Params (M) | Test F1 | IoU | GFLOPs | B=1 ms | B=4 ms | B=8 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static U-Net (Phase 1) | 31.04 | 0.6109 | 0.4398 | 385.34 | n/a | n/a | n/a |
| Dynamic U-Net, tau=0.5 (Phase 1) | 30.52 | 0.6156 | 0.4447 | 98.69 | n/a | n/a | n/a |
| SegFormer-B2 | 27.35 | 0.5947 | 0.4232 | 120.93 | 15.78 | 14.23 | 14.65 |
| ConvNeXt-Tiny U-Net | 31.14 | 0.6577 | 0.4900 | 65.28 | 9.68 | 7.90 | 7.71 |
| Dense ViT-B (host) | 86.72 | 0.6631 | 0.4960 | 218.13 | 12.20 | 12.13 | n/a |
| Entropy-ViT, tau=0.5 (ours) | 86.72 | 0.6468 | 0.4780 | 92.87 | 9.68 | 8.34 | 8.63 |

- Phase 2 removes 57.4% of the dense host's compute (218.13 to 92.87 GFLOPs) and runs 1.26x, 1.45x and 1.50x faster at batch 1, 4 and 8, for 0.016 F1.
- Active tokens track ground-truth road density at Pearson r = 0.8794, and at an identical active-token budget entropy routing scores 0.6468 F1 against 0.6372 for random routing and 0.6002 for inverted confidence.

Phase 1 latency is listed as `n/a` because it was never measured on CUDA, and the dense host has no batch-8 measurement.

## Repository Structure

```text
.
├── configs/default.yaml      # template config, not loaded by any module in src/
├── data/
│   ├── splits/               # seeded manifests: train.txt, val.txt, test.txt (775 / 166 / 167)
│   └── raw/                  # Massachusetts Roads tiles, gitignored
├── evaluation.ipynb          # Phase 1 evaluation: tau sweep, routing ablation, DeepLabV3 probe
├── models/                   # Phase 1 checkpoints, best_<model>.pth, gitignored
├── poster/                   # 2402CS11_ML_Project_Poster.pdf and .pptx
├── report/                   # 2402CS11_ML_Project_Report.pdf (Phase 1)
├── requirements.txt
├── results/
│   ├── figures/              # Pareto frontier, segmentation overlay, adaptive compute scatter
│   ├── phase2_report/        # fig1 to fig4, tables.md, tables.tex
│   ├── plots/                # class imbalance, RGB distribution, boundary overlay grid
│   ├── tables/               # data audit summary and Phase 1 training logs
│   ├── *_test_results.json   # one per model, the source of the table above
│   └── *_history.json        # per-epoch training curves
├── run.sh                    # installs requirements.txt into .venv
└── src/                      # modules listed below
```

Training artifacts are gitignored: Phase 1 writes `models/best_<model>.pth` and per-epoch logs to `results/tables/<model>_training_log.csv`, while the Phase 2 trainers write to `checkpoints/`.

### Phase 1 modules

| File | Role |
|---|---|
| `dataset.py` | Builds the seeded 70/15/15 filename manifests from `data/raw/tiff`. |
| `dataloaders.py` | Dataset class and DataLoaders, with the interpolation rules for images and masks. |
| `transforms.py` | Geometric augmentation for training, normalisation for validation and test. |
| `audit.py` | Training-fold integrity and class-balance report into `results/tables`. |
| `eda.py` | Class-imbalance, RGB distribution and boundary-grid figures into `results/plots`. |
| `entropy_gate.py` | Shannon entropy gate with a straight-through estimator. |
| `dynamic_unet.py` | Gated decoder stage and the dual-path sparse/dense decoder block. |
| `baselines.py` | Static U-Net and Soft Attention U-Net. |
| `losses.py` | `BCEDiceLoss` and `DynamicUNetLoss` (BCE, Dice, deep supervision, sparsity). |
| `metrics.py` | Confusion counts, micro F1 and IoU. |
| `train.py` | Phase 1 training entry point for the three from-scratch models. |
| `evaluation.ipynb` | Notebook walkthrough of the Phase 1 sweep, routing ablation and figures. |

### Phase 2 modules

| File | Role |
|---|---|
| `vit_host.py` | Dense ViT-B host: spatial stem, 32x32 tokens, linear decoder. |
| `profile_vit_host.py` | Verifies the host (parity, masking equivalence, one training step) and profiles it. |
| `train_vit.py` | Trains the dense host, with LLRD, drop path and AMP. |
| `entropy_vit.py` | Entropy-ViT: three gate stages, zero-sync slicing, Last-Layer Fusion. |
| `profile_entropy_vit.py` | Correctness checks and the keep-ratio speed sweep. |
| `train_entropy_vit.py` | Trains Entropy-ViT from the dense warm start, then the tau sweep and ablations. |
| `train_baselines.py` | ConvNeXt-Tiny U-Net and SegFormer-B2 on the same pipeline. |
| `generate_phase2_report.py` | Reads the result JSONs and writes `tables.md`, `tables.tex` and `fig1` to `fig4`. |

## Setup and Installation

Prerequisites: Python 3.10 or newer, and an NVIDIA GPU with CUDA for training. The reported runs were done on an RTX 4060 with 8 GB, on Windows, with CUDA AMP.

```bash
git clone https://github.com/Anjney-Lawaniya/ML_Project_CS3103_image_segmentation.git
cd ML_Project_CS3103_image_segmentation
git checkout phase2
```

Create and activate a virtual environment.

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

```bash
# Linux and macOS
python3 -m venv .venv
source .venv/bin/activate
```

Install PyTorch with the CUDA wheels, then the rest.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
pip install -r requirements.txt
```

`requirements.txt` lists `torch`, `torchvision`, `numpy`, `Pillow`, `tqdm`, `matplotlib`, `scipy`, `timm` and `transformers`. `timm` is needed for the ViT and ConvNeXt encoders; `transformers` is needed only for SegFormer-B2. `bash run.sh` does the same install into an existing `.venv`.

Dataset: download the Massachusetts Roads Dataset and place the paired files under `data/raw/tiff/train` for images and `data/raw/tiff/train_labels` for masks. `src/dataset.py` pairs an image with a mask by filename stem, case-insensitively, and writes the split manifests. `data/raw` is gitignored, so the tiles never enter the repository.

```text
data/raw/tiff/train/          # 1108 images
data/raw/tiff/train_labels/   # 1108 masks with matching stems
```

## Reproducing the Pipeline

Run from the repository root, in this order.

```bash
# Phase 1: data, audit, figures, then the three from-scratch models
python -m src.dataset                    # writes data/splits/*.txt, seed 67
python -m src.audit                      # writes results/tables/data_audit_summary.txt
python -m src.eda                        # writes results/plots/*.png
python -m src.train --model static_unet
python -m src.train --model attention_unet
python -m src.train --model dynamic_unet

# Phase 2: host, then Entropy-ViT
python -m src.profile_vit_host --pretrained
python -m src.train_vit
python -m src.profile_entropy_vit --dense-checkpoint checkpoints/dense_vit_best.pt
python -m src.train_entropy_vit

# Phase 2 baselines and report
python -m src.train_baselines --model all
python -m src.generate_phase2_report
```

`src.train_vit`, `src.train_entropy_vit` and `src.train_baselines` accept `--smoke-test` for a short end-to-end sanity run with separate `_smoke` outputs, and `--eval-only` (with `--checkpoint`) to re-evaluate a saved checkpoint without retraining. `src.train_entropy_vit` reads the dense checkpoint from `--dense-checkpoint`, which defaults to `checkpoints/dense_vit_best.pt`.

## Artifacts

- Phase 1 report: [report/2402CS11_ML_Project_Report.pdf](report/2402CS11_ML_Project_Report.pdf)
- Phase 2 tables: [results/phase2_report/tables.md](results/phase2_report/tables.md) and `tables.tex`
- Phase 2 figures: [fig1](results/phase2_report/fig1_pareto_frontiers.png), [fig2](results/phase2_report/fig2_adaptive_compute_scatter.png), [fig3](results/phase2_report/fig3_ablation_and_funnel.png), [fig4](results/phase2_report/fig4_qualitative_overlays.png)
- Summary figures: [Pareto frontier](results/figures/pareto_frontier.png), [segmentation overlay](results/figures/segmentation_overlay.png), [adaptive compute](results/figures/adaptive_compute_scatter.png)
- Poster: [poster/2402CS11_ML_Project_Poster.pdf](poster/2402CS11_ML_Project_Poster.pdf)

A standalone Phase 2 report PDF is not in this repository. The Phase 2 tables and figures above are the generated artifacts, and `src/generate_phase2_report.py` rebuilds them from the result JSONs.
