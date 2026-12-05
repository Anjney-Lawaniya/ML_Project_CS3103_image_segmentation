# Phase 2 report tables



## Table 1. Master cross-architecture comparison

Cross-architecture comparison on the 167 held-out test tiles. Phase 2 rows are loaded from the saved result JSONs; Phase 1 rows are reference values (see labels). Latency is ms/image with FPS in parentheses (CUDA AMP, real test tiles). Entropy-ViT GFLOPs are the exact per-tile mean.

| Model | Params (M) | F1 | IoU | BF1 | HD95 (px) | GFLOPs | B=1 ms (FPS) | B=4 ms (FPS) | B=8 ms (FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static U-Net (Phase 1 reference) | n/a | 0.6109 | 0.4398 | n/a | n/a | 385.34 | n/a | n/a | n/a |
| Dynamic U-Net, tau=0.5 (Phase 1 reference) | n/a | 0.6156 | 0.4447 | n/a | 62.83 | 234.89 | n/a | n/a | n/a |
| SegFormer-B2 | 27.35 | 0.5947 | 0.4232 | 0.7799 | 17.33 | 120.93 | 15.78 (63) | 14.23 (70) | 14.65 (68) |
| ConvNeXt-Tiny U-Net | 31.14 | 0.6577 | 0.4900 | 0.7886 | 14.54 | 65.28 | 9.68 (103) | 7.90 (127) | 7.71 (130) |
| Dense ViT-B | 86.72 | 0.6631 | 0.4960 | 0.7781 | 20.62 | 218.13 | 12.20 (82) | 12.13 (82) | n/a |
| Entropy-ViT (tau=0.3) | 86.72 | 0.6510 | 0.4826 | 0.7683 | 20.78 | 118.78 | 10.65 (94) | 10.31 (97) | 11.43 (87) |
| Entropy-ViT (tau=0.5) | 86.72 | 0.6468 | 0.4780 | 0.7582 | 22.20 | 92.87 | 9.68 (103) | 8.34 (120) | 8.63 (116) |
| Entropy-ViT (tau=0.7) | 86.72 | 0.6254 | 0.4550 | 0.7506 | 21.74 | 79.24 | 9.61 (104) | 7.85 (127) | 7.40 (135) |



## Table 2. Entropy-ViT tau Pareto sweep

Entropy-ViT tau sweep (physical pruning). s1, s2, s3 are active token ratios after blocks 2, 5 and 8. Speedups are relative to tau=0.0.

| tau | F1 | IoU | BF1 | HD95 (px) | Mean active | s1 | s2 | s3 | GFLOPs | B=1 ms | B=4 ms | B=8 ms | B=1 speedup | B=4 speedup | B=8 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.6540 | 0.4859 | 0.7705 | 22.85 | 100.0% | 100.0% | 100.0% | 100.0% | 218.13 | 12.21 | 12.12 | 12.95 | 1.00x | 1.00x | 1.00x |
| 0.1 | 0.6535 | 0.4853 | 0.7725 | 22.68 | 74.7% | 77.3% | 73.2% | 73.2% | 178.37 | 11.40 | 12.76 | 14.09 | 1.07x | 0.95x | 0.92x |
| 0.2 | 0.6530 | 0.4848 | 0.7699 | 21.30 | 46.7% | 50.3% | 45.0% | 44.0% | 137.94 | 10.66 | 11.47 | 12.82 | 1.14x | 1.06x | 1.01x |
| 0.3 | 0.6510 | 0.4826 | 0.7683 | 20.78 | 33.0% | 37.5% | 31.0% | 29.3% | 118.78 | 10.65 | 10.31 | 11.43 | 1.15x | 1.18x | 1.13x |
| 0.4 | 0.6495 | 0.4810 | 0.7636 | 23.17 | 22.8% | 27.5% | 20.8% | 19.0% | 105.01 | 10.22 | 9.25 | 10.03 | 1.19x | 1.31x | 1.29x |
| 0.5 | 0.6468 | 0.4780 | 0.7582 | 22.20 | 13.5% | 17.9% | 11.7% | 9.8% | 92.87 | 9.68 | 8.34 | 8.63 | 1.26x | 1.45x | 1.50x |
| 0.6 | 0.6367 | 0.4671 | 0.7548 | 21.97 | 6.6% | 9.9% | 5.2% | 3.6% | 84.17 | 10.13 | 8.01 | 7.74 | 1.21x | 1.51x | 1.67x |
| 0.7 | 0.6254 | 0.4550 | 0.7506 | 21.74 | 2.5% | 4.4% | 1.6% | 0.8% | 79.24 | 9.61 | 7.85 | 7.40 | 1.27x | 1.54x | 1.75x |
| 0.8 | 0.6080 | 0.4368 | 0.7458 | 22.92 | 0.7% | 1.4% | 0.3% | 0.1% | 77.11 | 8.68 | 7.80 | 7.37 | 1.41x | 1.55x | 1.76x |
| 0.9 | 0.5993 | 0.4278 | 0.7406 | 25.03 | 0.1% | 0.2% | 0.0% | 0.0% | 76.38 | 7.08 | 7.24 | 7.14 | 1.72x | 1.68x | 1.81x |



## Table 3. Budget-matched routing ablation (tau = 0.5)

Budget-matched routing ablation at tau=0.5: all three modes keep the same number of tokens per tile and stage. Pearson r (GT road density vs mean active token ratio, N=167): 0.8794.

| Routing | F1 | IoU | Precision | Recall | BF1 | HD95 (px) | Mean active | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Entropy (ours) | 0.6468 | 0.4780 | 0.6840 | 0.6135 | 0.7582 | 22.20 | 13.54% | 92.87 |
| Random | 0.6372 | 0.4676 | 0.6719 | 0.6060 | 0.7534 | 23.04 | 13.54% | 92.87 |
| Inverted confidence | 0.6002 | 0.4288 | 0.6515 | 0.5563 | 0.7401 | 24.71 | 7.38% | 85.38 |



**Pearson r (GT road density vs mean active token ratio, N=167): 0.8794**

