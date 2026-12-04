"""Training and evaluation pipeline for the dense pretrained ViT-B road segmenter.

Standalone Phase 2 script. It reuses the Phase 1 split, dataloaders, loss and
micro metrics unchanged, and trains `DenseViTSegmenter` from `src/vit_host.py`.

Run from the repository root:

    python -m src.train_vit                       # full training + test eval
    python -m src.train_vit --smoke-test          # ~30 s end-to-end check
    python -m src.train_vit --resume checkpoints/dense_vit_last.pt
    python -m src.train_vit --eval-only --checkpoint checkpoints/dense_vit_best.pt

Data parity with Phase 1
------------------------
`src.dataloaders.get_dataloaders` is used as is (70/15/15 split manifests in
data/splits, seed 67, 512x512). Phase 1 transforms normalize RGB with the
training-fold statistics (TRAIN_MEAN / TRAIN_STD in src/transforms.py), NOT
ImageNet statistics. The MAE ViT-B expects ImageNet normalization, so this
script converts each batch on the device with one exact affine map
(`ImageNetRenormalizer`): undo the Phase 1 normalization, then apply ImageNet
mean/std. Nothing is normalized twice and the Phase 1 files stay untouched.

Layer-wise learning-rate decay (LLRD)
-------------------------------------
layer_id 0      patch_embed, pos_embed, cls_token (and norm_pre if present)
layer_id 1..12  ViT blocks 0..11
final norm      top encoder LR (scale 1.0), same as block 11
spatial_stem and decoder: `--decoder-lr`, no decay across them

Encoder lr = encoder_lr * layer_decay ** (12 - layer_id), so block 11 trains at
`--encoder-lr` and the embeddings at encoder_lr * layer_decay ** 12.
`--layer-decay 1.0` gives a flat encoder LR. Weight decay is never applied to
1D parameters (biases, norms, BatchNorm), pos_embed or cls_token.

Learning-rate schedule
----------------------
Stepped once per EPOCH through LambdaLR with one multiplier per group: linear
warmup for `--warmup-epochs` (reaching the full LR on the last warmup epoch),
then cosine decay from each group's own base LR down to 1e-6. Every group
follows the same shape, so LLRD ratios are preserved through warmup and decay.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import statistics
import time
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from tqdm import tqdm

from src.dataloaders import get_dataloaders
from src.losses import BCEDiceLoss
from src.metrics import compute_confusion_counts, metrics_from_counts
from src.transforms import TRAIN_MEAN, TRAIN_STD
from src.vit_host import IMAGE_SIZE, DenseViTSegmenter

try:
    from scipy.ndimage import distance_transform_edt
except ImportError:  # falls back to torch.cdist in compute_hd95
    distance_transform_edt = None

LOGGER = logging.getLogger(__name__)

DEFAULT_SEED = 67
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MIN_LR = 1e-6
CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, PyTorch and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


class ImageNetRenormalizer(nn.Module):
    """Convert Phase 1 normalized images to ImageNet-normalized images.

    Phase 1 yields x = (raw - TRAIN_MEAN) / TRAIN_STD with raw in [0, 1].
    ImageNet normalization wants (raw - IM_MEAN) / IM_STD. Substituting
    raw = x * TRAIN_STD + TRAIN_MEAN gives one affine map:

        out = x * (TRAIN_STD / IM_STD) + (TRAIN_MEAN - IM_MEAN) / IM_STD
    """

    def __init__(self) -> None:
        super().__init__()
        train_mean = torch.tensor(TRAIN_MEAN, dtype=torch.float32)
        train_std = torch.tensor(TRAIN_STD, dtype=torch.float32)
        imagenet_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)
        imagenet_std = torch.tensor(IMAGENET_STD, dtype=torch.float32)
        self.register_buffer("scale", (train_std / imagenet_std).view(1, 3, 1, 1))
        self.register_buffer(
            "shift", ((train_mean - imagenet_mean) / imagenet_std).view(1, 3, 1, 1)
        )

    def forward(self, images: Tensor) -> Tensor:
        # [B, 3, 512, 512] -> [B, 3, 512, 512]
        return images * self.scale + self.shift


NUM_BLOCKS = 12
FINAL_LAYER_ID = NUM_BLOCKS + 1  # final norm, spatial stem and decoder


def layer_id_for(name: str) -> int | str:
    """Map a parameter name to an LLRD layer id, or "head" for stem/decoder."""
    if name.startswith(("decoder.", "spatial_stem.")):
        return "head"
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1  # blocks 0..11 -> 1..12
    if name.startswith("norm."):
        return FINAL_LAYER_ID  # final encoder LayerNorm
    return 0  # patch_embed, pos_embed, cls_token, norm_pre


def build_optimizer(
    model: DenseViTSegmenter,
    encoder_lr: float,
    decoder_lr: float,
    weight_decay: float,
    layer_decay: float = 0.75,
) -> torch.optim.AdamW:
    """AdamW with layer-wise LR decay on the encoder and decoder_lr on the head.

    Groups are keyed by (layer, decay/no_decay). Biases, LayerNorm and
    BatchNorm weights (all 1D), plus `pos_embed` and `cls_token`, get no decay.
    """
    groups: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        layer_id = layer_id_for(name)
        no_decay = parameter.ndim <= 1 or "pos_embed" in name or "cls_token" in name
        if layer_id == "head":
            lr = decoder_lr
            side = "stem_decoder" if name.startswith(("decoder.", "spatial_stem.")) else "head"
            label = side
        else:
            # The final norm sits above block 11 but trains at the top encoder LR.
            scale_id = min(int(layer_id), NUM_BLOCKS)
            lr = encoder_lr * layer_decay ** (NUM_BLOCKS - scale_id)
            label = f"enc_L{int(layer_id):02d}"
        key = f"{label}_{'no_decay' if no_decay else 'decay'}"
        entry = groups.setdefault(
            key,
            {
                "params": [],
                "lr": lr,
                "weight_decay": 0.0 if no_decay else weight_decay,
                "group_name": key,
                "is_encoder": layer_id != "head",
                "is_top_encoder": layer_id in (NUM_BLOCKS, FINAL_LAYER_ID),
            },
        )
        entry["params"].append(parameter)
    return torch.optim.AdamW(list(groups.values()))


def build_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LRScheduler:
    """Per-epoch linear warmup then cosine decay to MIN_LR, for every group.

    LambdaLR multiplies each group's initial LR by its own lambda, so LLRD
    ratios are preserved during warmup and the cosine floor is 1e-6 per group.
    """
    warmup_epochs = max(0, min(warmup_epochs, epochs - 1))
    cosine_epochs = max(epochs - warmup_epochs, 1)

    def make_lambda(base_lr: float):
        floor = min(MIN_LR / base_lr, 1.0) if base_lr > 0 else 0.0

        def multiplier(epoch_index: int) -> float:
            if epoch_index < warmup_epochs:
                return (epoch_index + 1) / warmup_epochs
            progress = min((epoch_index - warmup_epochs) / cosine_epochs, 1.0)
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return multiplier

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=[make_lambda(group["lr"]) for group in optimizer.param_groups]
    )


def current_lrs(optimizer: torch.optim.Optimizer) -> tuple[float, float]:
    """Return (top_encoder_lr, decoder_lr) currently in the optimizer."""
    top_encoder_lr = decoder_lr = float("nan")
    for group in optimizer.param_groups:
        if group.get("is_top_encoder"):
            top_encoder_lr = group["lr"]
        elif not group.get("is_encoder", True):
            decoder_lr = group["lr"]
    return top_encoder_lr, decoder_lr


def limited(loader: Iterable, max_batches: int | None) -> Iterable:
    """Yield at most `max_batches` batches (used by --smoke-test)."""
    return loader if max_batches is None else islice(loader, max_batches)


def num_batches(loader: Any, max_batches: int | None) -> int:
    total = len(loader)
    return total if max_batches is None else min(total, max_batches)


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    """Write a checkpoint via a temp file so an interrupt cannot corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


# --------------------------------------------------------------------------- #
# Train / validate
# --------------------------------------------------------------------------- #
def train_one_epoch(
    model: DenseViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    epochs: int,
    accumulation_steps: int,
    max_norm: float,
    max_batches: int | None,
) -> float:
    """One epoch with AMP, gradient accumulation and clipping. Returns mean loss."""
    model.train()
    total_batches = num_batches(loader, max_batches)
    total_loss, sample_count = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(
        limited(loader, max_batches), total=total_batches, desc=f"Train {epoch}/{epochs}", leave=False
    )
    for batch_index, (images, targets) in enumerate(progress):
        images = renormalizer(images.to(device, non_blocking=True))
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)  # [B, 1, 512, 512]
            loss = criterion(logits, targets)
        scaler.scale(loss / accumulation_steps).backward()
        at_boundary = (batch_index + 1) % accumulation_steps == 0
        at_end = batch_index + 1 == total_batches
        if at_boundary or at_end:
            scaler.unscale_(optimizer)  # unscale before clipping
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        batch_size = images.shape[0]
        total_loss += float(loss.detach().item()) * batch_size
        sample_count += batch_size
        progress.set_postfix(loss=f"{loss.detach().item():.4f}")
    return total_loss / max(sample_count, 1)


@torch.no_grad()
def validate(
    model: DenseViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    criterion: nn.Module,
    device: torch.device,
    desc: str,
    max_batches: int | None,
) -> dict[str, float]:
    """Loss plus micro-aggregated (pooled TP/FP/FN/TN) F1, IoU, precision, recall."""
    model.eval()
    pooled = {"true_positives": 0, "false_positives": 0, "false_negatives": 0, "true_negatives": 0}
    total_loss, sample_count = 0.0, 0
    for images, targets in tqdm(
        limited(loader, max_batches), total=num_batches(loader, max_batches), desc=desc, leave=False
    ):
        images = renormalizer(images.to(device, non_blocking=True))
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        counts = compute_confusion_counts(logits.float(), targets.float())
        for key, value in counts.items():
            pooled[key] += value
        total_loss += float(loss.item()) * images.shape[0]
        sample_count += images.shape[0]
    metrics = metrics_from_counts(pooled)
    return {"loss": total_loss / max(sample_count, 1), **metrics}


# --------------------------------------------------------------------------- #
# Topology metrics (ported from evaluation.ipynb; no equivalent exists in src/)
# --------------------------------------------------------------------------- #
def extract_binary_boundary(binary_mask: Tensor, radius: int = 1) -> Tensor:
    """Boundary pixels of a [B, 1, H, W] mask via dilation minus erosion."""
    binary_mask = binary_mask.float()
    kernel = 2 * radius + 1
    padded = functional.pad(binary_mask, (radius,) * 4, mode="replicate")
    dilated = functional.max_pool2d(padded, kernel_size=kernel, stride=1)
    eroded = -functional.max_pool2d(-padded, kernel_size=kernel, stride=1)
    return dilated > eroded


def compute_boundary_f1(logits: Tensor, targets: Tensor, boundary_radius: int = 1, tolerance_radius: int = 2) -> float:
    """Boundary F1 with a 2 px tolerance (same definition as the notebook)."""
    predicted = extract_binary_boundary(torch.sigmoid(logits) >= 0.5, radius=boundary_radius)
    target = extract_binary_boundary(targets >= 0.5, radius=boundary_radius)
    kernel = 2 * tolerance_radius + 1
    predicted_zone = functional.max_pool2d(predicted.float(), kernel, 1, tolerance_radius) > 0
    target_zone = functional.max_pool2d(target.float(), kernel, 1, tolerance_radius) > 0
    matched_predicted = int((predicted & target_zone).sum().item())
    matched_target = int((target & predicted_zone).sum().item())
    predicted_count, target_count = int(predicted.sum().item()), int(target.sum().item())
    if predicted_count == 0 and target_count == 0:
        return 1.0
    precision = matched_predicted / predicted_count if predicted_count else 0.0
    recall = matched_target / target_count if target_count else 0.0
    return 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def compute_hd95(logits: Tensor, targets: Tensor, boundary_radius: int = 1) -> tuple[float, bool]:
    """95th percentile Hausdorff distance for one tile. Returns (value, valid)."""
    predicted = extract_binary_boundary(torch.sigmoid(logits) >= 0.5, radius=boundary_radius)[0, 0]
    target = extract_binary_boundary(targets >= 0.5, radius=boundary_radius)[0, 0]
    predicted_xy = torch.nonzero(predicted, as_tuple=False).float()
    target_xy = torch.nonzero(target, as_tuple=False).float()
    if predicted_xy.numel() == 0 and target_xy.numel() == 0:
        return 0.0, True
    if predicted_xy.numel() == 0 or target_xy.numel() == 0:
        height, width = predicted.shape
        return float((height * height + width * width) ** 0.5), False
    if distance_transform_edt is not None:
        predicted_np, target_np = predicted.cpu().numpy(), target.cpu().numpy()
        to_target = distance_transform_edt(~target_np)[predicted_np]
        to_predicted = distance_transform_edt(~predicted_np)[target_np]
        return float(np.percentile(np.concatenate((to_target, to_predicted)), 95)), True

    def directed(source: Tensor, destination: Tensor) -> Tensor:
        chunks = [
            torch.cdist(source[i : i + 1024], destination).min(dim=1).values
            for i in range(0, source.shape[0], 1024)
        ]
        return torch.cat(chunks)

    both = torch.cat((directed(predicted_xy, target_xy), directed(target_xy, predicted_xy)))
    return float(torch.quantile(both, 0.95).item()), True


@torch.no_grad()
def evaluate_test(
    model: DenseViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None,
) -> dict[str, Any]:
    """Micro metrics plus per-tile Boundary F1 and HD95 on the test split."""
    model.eval()
    pooled = {"true_positives": 0, "false_positives": 0, "false_negatives": 0, "true_negatives": 0}
    boundary_scores: list[float] = []
    hd95_values: list[float] = []
    total_loss, tile_count = 0.0, 0
    for images, targets in tqdm(
        limited(loader, max_batches), total=num_batches(loader, max_batches), desc="Test", leave=False
    ):
        images = renormalizer(images.to(device, non_blocking=True))
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        logits = logits.float()
        for key, value in compute_confusion_counts(logits, targets.float()).items():
            pooled[key] += value
        for index in range(images.shape[0]):
            tile_logits, tile_targets = logits[index : index + 1], targets[index : index + 1]
            boundary_scores.append(compute_boundary_f1(tile_logits, tile_targets))
            hd95, valid = compute_hd95(tile_logits, tile_targets)
            if valid:
                hd95_values.append(hd95)
        total_loss += float(loss.item()) * images.shape[0]
        tile_count += images.shape[0]
    metrics = metrics_from_counts(pooled)
    return {
        "num_tiles": tile_count,
        "loss": total_loss / max(tile_count, 1),
        "micro_f1": metrics["f1_score"],
        "micro_iou": metrics["iou"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "boundary_f1_mean": float(np.mean(boundary_scores)) if boundary_scores else float("nan"),
        "hd95_median": float(statistics.median(hd95_values)) if hd95_values else float("nan"),
        "hd95_valid_tiles": len(hd95_values),
    }


# --------------------------------------------------------------------------- #
# Compute and latency
# --------------------------------------------------------------------------- #
def measure_flops(model: DenseViTSegmenter, device: torch.device) -> dict[str, float] | None:
    """Encoder / stem / decoder / total GFLOPs for one [1, 3, 512, 512] image."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        LOGGER.warning("torch.utils.flop_counter unavailable; skipping FLOPs (needs PyTorch >= 2.1)")
        return None
    model.eval()
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as stem_counter:
            stem_features = model.forward_stem(image)
        with FlopCounterMode(display=False) as encoder_counter:
            tokens, _ = model.forward_encoder(image)
        with FlopCounterMode(display=False) as decoder_counter:
            model.forward_decoder(tokens, stem_features)
    stem = stem_counter.get_total_flops() / 1e9
    encoder = encoder_counter.get_total_flops() / 1e9
    decoder = decoder_counter.get_total_flops() / 1e9
    total = encoder + stem + decoder
    return {
        "encoder_gflops": encoder,
        "stem_gflops": stem,
        "decoder_gflops": decoder,
        "stem_decoder_gflops": stem + decoder,
        "total_gflops": total,
        "encoder_share_percent": 100.0 * encoder / total if total else float("nan"),
    }


@torch.no_grad()
def measure_latency(
    model: DenseViTSegmenter, device: torch.device, warmup: int, iterations: int
) -> dict[str, dict[str, float]] | None:
    """Wall-clock ms/image and FPS at batch 1 and 4 (AMP, cuda.synchronize)."""
    if device.type != "cuda":
        LOGGER.warning("CUDA unavailable; skipping latency benchmark")
        return None
    model.eval()
    results: dict[str, dict[str, float]] = {}
    for batch_size in (1, 4):
        images = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.amp.autocast("cuda"):
            for _ in range(warmup):
                model(images)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iterations):
                model(images)
            torch.cuda.synchronize()
        ms_per_image = 1000.0 * (time.perf_counter() - start) / (iterations * batch_size)
        results[f"batch_{batch_size}"] = {"ms_per_image": ms_per_image, "fps": 1000.0 / ms_per_image}
    return results


def print_summary(results: dict[str, Any]) -> None:
    """Readable table of the final test results."""
    test = results["test"]
    rows = [
        ("Test tiles", f"{test['num_tiles']}"),
        ("Test Micro-F1", f"{test['micro_f1']:.5f}"),
        ("Test Micro-IoU", f"{test['micro_iou']:.5f}"),
        ("Precision", f"{test['precision']:.5f}"),
        ("Recall", f"{test['recall']:.5f}"),
        ("Boundary F1 (mean per tile)", f"{test['boundary_f1_mean']:.5f}"),
        ("Median HD95 (px)", f"{test['hd95_median']:.3f}"),
    ]
    flops = results.get("compute")
    if flops:
        rows += [
            ("ViT Encoder GFLOPs", f"{flops['encoder_gflops']:.2f}"),
            ("Spatial Stem + Decoder GFLOPs", f"{flops['stem_decoder_gflops']:.2f}"),
            ("Total GFLOPs", f"{flops['total_gflops']:.2f}"),
            ("ViT Encoder Share", f"{flops['encoder_share_percent']:.1f}%"),
        ]
    for name, entry in (results.get("latency") or {}).items():
        rows.append((f"Latency {name.replace('_', ' ')}", f"{entry['ms_per_image']:.2f} ms/img, {entry['fps']:.1f} FPS"))
    width = max(len(name) for name, _ in rows)
    print("\n" + "=" * (width + 28))
    print("Dense ViT-B test summary")
    print("=" * (width + 28))
    for name, value in rows:
        print(f"{name:<{width}}  {value}")
    print("=" * (width + 28))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=2, help="Effective batch = batch-size x this")
    parser.add_argument("--encoder-lr", type=float, default=2e-4, help="Peak LR of the top ViT block, before LLRD")
    parser.add_argument("--decoder-lr", type=float, default=1e-3, help="LR for spatial_stem and decoder")
    parser.add_argument("--layer-decay", type=float, default=0.75, help="LLRD factor per layer (1.0 = flat encoder LR)")
    parser.add_argument("--drop-path-rate", type=float, default=0.1, help="Stochastic depth rate of the ViT blocks")
    parser.add_argument("--no-spatial-stem", action="store_true", help="Ablation: stemless decoder")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic algorithms (slower)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (0 disables multiprocessing)")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--backbone-name", default="vit_base_patch16_224.mae")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading pretrained weights")
    parser.add_argument("--resume", type=str, default=None, help="Path to a *_last.pt checkpoint to resume from")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; evaluate a checkpoint on test")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for --eval-only (default: best)")
    parser.add_argument("--smoke-test", action="store_true", help="2 train / 2 val / 2 test batches, 1 epoch, separate outputs")
    options = parser.parse_args(arguments)
    for name in ("epochs", "batch_size", "grad_accum_steps"):
        if getattr(options, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 < options.layer_decay <= 1.0:
        parser.error("--layer-decay must be in (0, 1]")
    if not 0.0 <= options.drop_path_rate < 1.0:
        parser.error("--drop-path-rate must be in [0, 1)")
    if options.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    return options


def main(arguments: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    options = parse_args(arguments)
    smoke = options.smoke_test
    max_batches = 2 if smoke else None
    if smoke:
        options.epochs = 1
        options.num_workers = 0  # fastest startup; avoids worker spawn on Windows
    tag = "dense_vit_smoke" if smoke else "dense_vit"
    best_path = CHECKPOINT_DIR / f"{tag}_best.pt"
    last_path = CHECKPOINT_DIR / f"{tag}_last.pt"
    history_path = RESULTS_DIR / f"{tag}_history.json"
    results_path = RESULTS_DIR / f"{tag}_test_results.json"

    seed_everything(options.seed, options.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Device: %s | smoke=%s | seed=%d", device, smoke, options.seed)

    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=options.batch_size,
        num_workers=options.num_workers,
        data_dir=options.data_dir,
        splits_dir=options.splits_dir,
    )
    LOGGER.info(
        "Split sizes: train=%d val=%d test=%d",
        len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset),
    )

    # Pretrained weights are only needed for a fresh run; resume/eval load a full state dict.
    fresh_run = not options.eval_only and options.resume is None
    use_spatial_stem = not options.no_spatial_stem
    source_checkpoint = options.resume or (
        None if fresh_run else (options.checkpoint or str(best_path))
    )
    if source_checkpoint and Path(source_checkpoint).is_file():
        saved_args = torch.load(source_checkpoint, map_location="cpu", weights_only=True).get("args", {})
        # Checkpoints from before the stem existed have no "no_spatial_stem" key.
        saved_stem = not saved_args.get("no_spatial_stem", True) if saved_args else use_spatial_stem
        if saved_stem != use_spatial_stem:
            LOGGER.warning(
                "Checkpoint was trained with spatial_stem=%s; overriding the CLI value (%s)",
                saved_stem, use_spatial_stem,
            )
            use_spatial_stem = saved_stem
            options.no_spatial_stem = not use_spatial_stem
    model = DenseViTSegmenter(
        backbone_name=options.backbone_name,
        pretrained=fresh_run and not options.no_pretrained,
        drop_path_rate=options.drop_path_rate,
        use_spatial_stem=use_spatial_stem,
    ).to(device)
    LOGGER.info("Spatial stem: %s | drop_path_rate=%.3f", use_spatial_stem, options.drop_path_rate)
    renormalizer = ImageNetRenormalizer().to(device)
    criterion = BCEDiceLoss()
    args_record = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(options).items()}

    if not options.eval_only:
        optimizer = build_optimizer(
            model, options.encoder_lr, options.decoder_lr, options.weight_decay, options.layer_decay
        )
        scheduler = build_scheduler(optimizer, options.epochs, options.warmup_epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        start_epoch, best_val_f1, history = 1, float("-inf"), []

        if options.resume:
            state = torch.load(options.resume, map_location=device, weights_only=True)
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            scaler.load_state_dict(state["scaler_state_dict"])
            start_epoch = int(state["epoch"]) + 1
            best_val_f1 = float(state["best_val_f1"])
            if history_path.is_file():
                history = [row for row in json.loads(history_path.read_text("utf-8")) if row["epoch"] < start_epoch]
            LOGGER.info("Resumed from %s at epoch %d (best val F1 %.5f)", options.resume, start_epoch, best_val_f1)

        for epoch in range(start_epoch, options.epochs + 1):
            started = time.perf_counter()
            top_encoder_lr, decoder_lr = current_lrs(optimizer)
            train_loss = train_one_epoch(
                model, train_loader, renormalizer, criterion, optimizer, scaler, device,
                epoch, options.epochs, options.grad_accum_steps, options.max_grad_norm, max_batches,
            )
            val = validate(model, val_loader, renormalizer, criterion, device, f"Valid {epoch}/{options.epochs}", max_batches)
            scheduler.step()
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val["loss"],
                "val_f1": val["f1_score"],
                "val_iou": val["iou"],
                "val_precision": val["precision"],
                "val_recall": val["recall"],
                "top_encoder_lr": top_encoder_lr,
                "encoder_lr": top_encoder_lr,  # kept for compatibility with the 25-epoch history format
                "decoder_lr": decoder_lr,
                "epoch_seconds": time.perf_counter() - started,
            }
            history.append(row)
            write_json(history, history_path)
            improved = val["f1_score"] > best_val_f1
            if improved:
                best_val_f1 = val["f1_score"]
            payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch": epoch,
                "best_val_f1": best_val_f1,
                "args": args_record,
            }
            atomic_save(payload, last_path)
            if improved:
                atomic_save(payload, best_path)
            LOGGER.info(
                "Epoch %d/%d | train_loss=%.5f | val_loss=%.5f | F1=%.5f | IoU=%.5f | P=%.5f | R=%.5f | lr(top enc/dec)=%.2e/%.2e | %.0fs%s",
                epoch, options.epochs, train_loss, val["loss"], val["f1_score"], val["iou"],
                val["precision"], val["recall"], top_encoder_lr, decoder_lr, row["epoch_seconds"], " | new best" if improved else "",
            )

    # ---- Held-out test evaluation of the best (or given) checkpoint ----
    checkpoint_path = Path(options.checkpoint) if options.checkpoint else best_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    LOGGER.info("Evaluating %s (epoch %s) on the test split", checkpoint_path, state.get("epoch"))
    test = evaluate_test(model, test_loader, renormalizer, criterion, device, max_batches)
    compute = measure_flops(model, device)
    latency = measure_latency(
        model, device, warmup=2 if smoke else 20, iterations=5 if smoke else 100
    )
    stem_count = sum(p.numel() for n, p in model.named_parameters() if n.startswith("spatial_stem."))
    decoder_count = sum(p.numel() for n, p in model.named_parameters() if n.startswith("decoder."))
    encoder_count = sum(p.numel() for p in model.parameters()) - stem_count - decoder_count
    results = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": state.get("epoch"),
        "best_val_f1": state.get("best_val_f1"),
        "smoke_test": smoke,
        "spatial_stem": use_spatial_stem,
        "test": test,
        "compute": compute,
        "latency": latency,
        "parameters_millions": {
            "encoder": encoder_count / 1e6,
            "spatial_stem": stem_count / 1e6,
            "decoder": decoder_count / 1e6,
            "stem_decoder": (stem_count + decoder_count) / 1e6,
            "total": (encoder_count + stem_count + decoder_count) / 1e6,
        },
        "device": str(device),
        "args": args_record,
    }
    write_json(results, results_path)
    print_summary(results)
    LOGGER.info("Wrote %s", results_path)


if __name__ == "__main__":
    main()
