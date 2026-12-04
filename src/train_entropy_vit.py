"""Train, sweep and ablate the entropy-gated dense ViT-B road segmenter.

Standalone Phase 2 script. Data, split, normalization, seeding, metrics and
checkpoint helpers are imported from `src.train_vit` (and through it from the
Phase 1 modules), so there is no drift from the dense baseline.

    python -m src.train_entropy_vit                         # Phase A + Phase B + full test evaluation
    python -m src.train_entropy_vit --smoke-test            # quick end-to-end check, *_smoke outputs
    python -m src.train_entropy_vit --resume checkpoints/entropy_vit_last.pt
    python -m src.train_entropy_vit --eval-only --checkpoint checkpoints/entropy_vit_best.pt

Schedule (default 25 epochs)
----------------------------
Phase A, epochs 1..--aux-warmup-epochs (3): everything is frozen except the aux
heads. Dense forward at tau = 0 (frozen encoder under no_grad, only up to the last
gated block, model in eval mode so BatchNorm statistics from the dense
checkpoint and DropPath are untouched). Loss is only
the aux BCE against the 16x16 average-pooled road mask, averaged over the 3
stages. Constant LR --aux-warmup-lr, AdamW weight decay 0.01. Validation still
runs the real physical pruning at --train-tau so routing progress is visible.

Phase B, the remaining epochs (22): all parameters train with entropy routing
at --train-tau. AdamW (wd 0.05, none on 1D params, pos_embed, cls_token), LLRD
for the encoder (--encoder-lr at block 11), --decoder-lr for spatial_stem and
decoder, --aux-lr for the aux heads. Two-epoch linear warmup, then cosine to
1e-6 at the last epoch (same per-group LambdaLR as train_vit.py).
loss = main (BCE+Dice) + aux_weight * aux + sparsity_weight(epoch) * sparsity,
with the sparsity weight rising linearly from 0 at the first Phase B epoch to
--sparsity-weight at epoch --sparsity-ramp-epochs of Phase B, then constant.

Test evaluation uses one tile at a time (B=1) so FLOPs are exact per tile
(FlopCounterMode around every forward) and per-tile records are exact. Latency
is measured separately on real test tiles at B=1, 4 and 8 with AMP.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from tqdm import tqdm

from src.dataloaders import get_dataloaders
from src.entropy_vit import EntropyViTSegmenter
from src.losses import BCEDiceLoss
from src.metrics import compute_confusion_counts, metrics_from_counts
from src.train_vit import (
    CHECKPOINT_DIR,
    DEFAULT_SEED,
    MIN_LR,
    RESULTS_DIR,
    ImageNetRenormalizer,
    atomic_save,
    build_scheduler,
    compute_boundary_f1,
    compute_hd95,
    layer_id_for,
    limited,
    num_batches,
    seed_everything,
    write_json,
)

LOGGER = logging.getLogger(__name__)
NUM_BLOCKS = 12
ROUTING_ABLATIONS = ("entropy", "random", "inverted_confidence")


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def aux_loss_fn(aux_logits: Sequence[Tensor], roads: Tensor) -> Tensor:
    """Mean over stages of BCE(aux logits [B,1,32,32], avg-pooled road mask)."""
    coarse = functional.avg_pool2d(roads.float(), 16)  # [B, 1, 32, 32]
    losses = [functional.binary_cross_entropy_with_logits(aux.float(), coarse) for aux in aux_logits]
    return sum(losses) / len(losses)


def sparsity_loss_fn(stage_masks: Sequence[Tensor]) -> Tensor:
    """Mean over stages of the mean STE mask value (differentiates through H)."""
    return sum(mask.float().mean() for mask in stage_masks) / len(stage_masks)


def sparsity_weight_for(phase_b_epoch: int, target: float, ramp_epochs: int) -> float:
    """0 at the first Phase B epoch, `target` at epoch `ramp_epochs`, constant after."""
    if ramp_epochs <= 1:
        return target
    return target * min(1.0, (phase_b_epoch - 1) / (ramp_epochs - 1))


# --------------------------------------------------------------------------- #
# Optimizers
# --------------------------------------------------------------------------- #
def freeze_all_but_aux(model: EntropyViTSegmenter) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("aux_heads.")


def unfreeze_all(model: EntropyViTSegmenter) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def build_phase_a_optimizer(model: EntropyViTSegmenter, lr: float) -> torch.optim.AdamW:
    parameters = [p for p in model.aux_heads.parameters()]
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=0.01)


def build_phase_b_optimizer(
    model: EntropyViTSegmenter,
    encoder_lr: float,
    decoder_lr: float,
    aux_lr: float,
    weight_decay: float,
    layer_decay: float,
) -> torch.optim.AdamW:
    """LLRD encoder groups + decoder/stem groups + aux head groups; no decay on 1D params."""
    groups: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        no_decay = parameter.ndim <= 1 or "pos_embed" in name or "cls_token" in name
        if name.startswith("aux_heads."):
            label, lr, kind, top = "aux", aux_lr, "aux", False
        else:
            layer_id = layer_id_for(name)
            if layer_id == "head":
                label, lr, kind, top = "stem_decoder", decoder_lr, "decoder", False
            else:
                scale_id = min(int(layer_id), NUM_BLOCKS)  # final norm trains at the top encoder LR
                lr = encoder_lr * layer_decay ** (NUM_BLOCKS - scale_id)
                label, kind, top = f"enc_L{int(layer_id):02d}", "encoder", int(layer_id) >= NUM_BLOCKS
        key = f"{label}_{'no_decay' if no_decay else 'decay'}"
        entry = groups.setdefault(
            key,
            {
                "params": [],
                "lr": lr,
                "weight_decay": 0.0 if no_decay else weight_decay,
                "group_name": key,
                "kind": kind,
                "is_top_encoder": top,
            },
        )
        entry["params"].append(parameter)
    return torch.optim.AdamW(list(groups.values()))


def current_lrs(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Top encoder, decoder and aux learning rates currently in the optimizer."""
    lrs = {"top_encoder_lr": float("nan"), "decoder_lr": float("nan"), "aux_lr": float("nan")}
    for group in optimizer.param_groups:
        kind = group.get("kind")
        if kind == "encoder" and group.get("is_top_encoder"):
            lrs["top_encoder_lr"] = group["lr"]
        elif kind == "decoder":
            lrs["decoder_lr"] = group["lr"]
        elif kind == "aux" or kind is None:
            lrs["aux_lr"] = group["lr"]
    return lrs


# --------------------------------------------------------------------------- #
# Ratio helpers
# --------------------------------------------------------------------------- #
def per_sample_stage_ratios(stage_masks: Sequence[Tensor]) -> Tensor:
    """[S, B] fraction of the 1024 tokens still active after each stage."""
    return torch.stack([(mask.detach() > 0.5).float().mean(dim=1) for mask in stage_masks])


def mean_ratio_from_stages(stage_ratios: Sequence[float], prune_after: Sequence[int], depth: int, last_layer_fusion: bool) -> float:
    """Mean active ratio over the pruned intermediate blocks (3..10 by default)."""
    end = depth - 1 if last_layer_fusion else depth
    values = []
    for block in range(prune_after[0] + 1, end):
        stage = max(i for i, p in enumerate(prune_after) if p < block)
        values.append(stage_ratios[stage])
    return float(sum(values) / len(values)) if values else 1.0


# --------------------------------------------------------------------------- #
# Phase A / Phase B epochs
# --------------------------------------------------------------------------- #
def train_phase_a_epoch(
    model: EntropyViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    epochs: int,
    accumulation_steps: int,
    max_norm: float,
    max_batches: Optional[int],
) -> float:
    """Aux-only calibration. The model stays in eval mode (BN and DropPath untouched)."""
    model.eval()
    model.physical_pruning = False  # dense masked path at tau = 0
    total_batches = num_batches(loader, max_batches)
    total_loss, samples = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(limited(loader, max_batches), total=total_batches, desc=f"PhaseA {epoch}/{epochs}", leave=False)
    for batch_index, (images, roads) in enumerate(progress):
        images = renormalizer(images.to(device, non_blocking=True))
        roads = roads.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            # Dense forward (tau = 0: every token active) through the last gated block only.
            # The frozen encoder runs without autograd; only the aux heads see gradients,
            # so no STE gradient can leak between stages.
            with torch.no_grad():
                tokens = model.embed_tokens(images)
                stage_features = []
                for block_idx, blk in enumerate(model.blocks):
                    tokens = blk(tokens)
                    if block_idx in model.prune_after_blocks:
                        stage_features.append(tokens[:, 1:])
                    if block_idx >= model.prune_after_blocks[-1]:
                        break
            aux_logits = [
                model._aux_logits(stage, features).reshape(-1, 1, 32, 32)
                for stage, features in enumerate(stage_features)
            ]
            loss = aux_loss_fn(aux_logits, roads)
        scaler.scale(loss / accumulation_steps).backward()
        if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == total_batches:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.aux_heads.parameters(), max_norm=max_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().item()) * images.shape[0]
        samples += images.shape[0]
        progress.set_postfix(aux=f"{loss.detach().item():.4f}")
    return total_loss / max(samples, 1)


def train_phase_b_epoch(
    model: EntropyViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    epochs: int,
    options: argparse.Namespace,
    sparsity_weight: float,
    max_batches: Optional[int],
) -> dict[str, float]:
    """Joint fine-tuning with entropy routing at --train-tau (STE masked path)."""
    model.train()
    total_batches = num_batches(loader, max_batches)
    sums = {"loss": 0.0, "main": 0.0, "aux": 0.0, "sparsity": 0.0}
    samples = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(limited(loader, max_batches), total=total_batches, desc=f"PhaseB {epoch}/{epochs}", leave=False)
    for batch_index, (images, roads) in enumerate(progress):
        images = renormalizer(images.to(device, non_blocking=True))
        roads = roads.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            output = model(images, tau=options.train_tau, return_aux=True)
            main_loss = criterion(output.logits, roads)
            aux_loss = aux_loss_fn(output.aux_logits, roads)
            sparsity_loss = sparsity_loss_fn(output.stage_masks)
            loss = main_loss + options.aux_weight * aux_loss + sparsity_weight * sparsity_loss
        scaler.scale(loss / options.grad_accum_steps).backward()
        if (batch_index + 1) % options.grad_accum_steps == 0 or batch_index + 1 == total_batches:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=options.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        count = images.shape[0]
        for key, value in (("loss", loss), ("main", main_loss), ("aux", aux_loss), ("sparsity", sparsity_loss)):
            sums[key] += float(value.detach().item()) * count
        samples += count
        progress.set_postfix(loss=f"{loss.detach().item():.4f}")
    return {key: value / max(samples, 1) for key, value in sums.items()}


@torch.no_grad()
def validate(
    model: EntropyViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    criterion: nn.Module,
    device: torch.device,
    tau: float,
    desc: str,
    max_batches: Optional[int],
) -> dict[str, Any]:
    """Validation with the real physical pruning path at `tau`."""
    model.eval()
    model.physical_pruning = True
    pooled = {"true_positives": 0, "false_positives": 0, "false_negatives": 0, "true_negatives": 0}
    total_loss, samples = 0.0, 0
    stage_sums: Optional[np.ndarray] = None
    mean_ratio_sum = 0.0
    prune_after, depth = model.prune_after_blocks, len(model.blocks)
    for images, targets in tqdm(limited(loader, max_batches), total=num_batches(loader, max_batches), desc=desc, leave=False):
        images = renormalizer(images.to(device, non_blocking=True))
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            output = model(images, tau=tau, return_aux=True)
            loss = criterion(output.logits, targets)
        for key, value in compute_confusion_counts(output.logits.float(), targets.float()).items():
            pooled[key] += value
        ratios = per_sample_stage_ratios(output.stage_masks).cpu().numpy()  # [S, B]
        stage_sums = ratios.sum(axis=1) if stage_sums is None else stage_sums + ratios.sum(axis=1)
        for sample in range(ratios.shape[1]):
            mean_ratio_sum += mean_ratio_from_stages(ratios[:, sample].tolist(), prune_after, depth, model.last_layer_fusion)
        total_loss += float(loss.item()) * images.shape[0]
        samples += images.shape[0]
    metrics = metrics_from_counts(pooled)
    samples = max(samples, 1)
    stage_ratios = (stage_sums / samples).tolist() if stage_sums is not None else []
    return {
        "loss": total_loss / samples,
        **metrics,
        "active_ratio": mean_ratio_sum / samples,
        "active_ratio_per_stage": stage_ratios,
    }


# --------------------------------------------------------------------------- #
# Test evaluation
# --------------------------------------------------------------------------- #
class TileAccumulator:
    """Accumulates pooled counts, per-tile topology metrics, ratios and FLOPs."""

    def __init__(self, tile_ids: Sequence[str], prune_after: Sequence[int], depth: int, last_layer_fusion: bool) -> None:
        self.tile_ids = list(tile_ids)
        self.prune_after, self.depth, self.llf = tuple(prune_after), depth, last_layer_fusion
        self.pooled = {"true_positives": 0, "false_positives": 0, "false_negatives": 0, "true_negatives": 0}
        self.boundary: list[float] = []
        self.hd95: list[float] = []
        self.records: list[dict[str, Any]] = []
        self.flops: list[float] = []

    def add(self, logits: Tensor, targets: Tensor, stage_ratios: Sequence[float], gflops: Optional[float]) -> None:
        logits, targets = logits.float(), targets.float()
        counts = compute_confusion_counts(logits, targets)
        for key, value in counts.items():
            self.pooled[key] += value
        self.boundary.append(compute_boundary_f1(logits, targets))
        distance, valid = compute_hd95(logits, targets)
        if valid:
            self.hd95.append(distance)
        mean_ratio = mean_ratio_from_stages(stage_ratios, self.prune_after, self.depth, self.llf)
        if gflops is not None:
            self.flops.append(gflops)
        index = len(self.records)
        self.records.append(
            {
                "tile_id": self.tile_ids[index] if index < len(self.tile_ids) else str(index),
                "gt_road_density_percent": float(100.0 * (targets >= 0.5).float().mean().item()),
                "mean_active_ratio": mean_ratio,
                "stage_active_ratios": [float(r) for r in stage_ratios],
                "tile_f1": metrics_from_counts(counts)["f1_score"],
                "gflops": gflops,
            }
        )

    def summary(self) -> dict[str, Any]:
        metrics = metrics_from_counts(self.pooled)
        stage = np.array([r["stage_active_ratios"] for r in self.records]) if self.records else np.zeros((0, 0))
        result = {
            "num_tiles": len(self.records),
            "micro_f1": metrics["f1_score"],
            "micro_iou": metrics["iou"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "boundary_f1_mean": float(np.mean(self.boundary)) if self.boundary else float("nan"),
            "hd95_median": float(statistics.median(self.hd95)) if self.hd95 else float("nan"),
            "hd95_valid_tiles": len(self.hd95),
            "mean_active_ratio": float(np.mean([r["mean_active_ratio"] for r in self.records])) if self.records else float("nan"),
            "active_ratio_per_stage": stage.mean(axis=0).tolist() if stage.size else [],
        }
        if self.flops:
            result["mean_total_gflops"] = float(np.mean(self.flops))
            result["gflops_tiles_counted"] = len(self.flops)
        return result


def make_flop_counter():
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    return FlopCounterMode


@torch.no_grad()
def run_tiles(
    model: EntropyViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    device: torch.device,
    tile_ids: Sequence[str],
    max_batches: Optional[int],
    tau: float,
    routing_mode: str = "entropy",
    budget_from: Optional[list[list[int]]] = None,
    seed: int = DEFAULT_SEED,
    desc: str = "Test",
) -> tuple[TileAccumulator, list[list[int]]]:
    """Evaluate every tile one at a time (B=1), with exact per-tile FLOPs.

    routing_mode "random" is exact budget matched: `budget_from` holds, per tile,
    the number of active tokens after each stage of the entropy run, and a
    nested random mask with exactly those counts is forced for every stage.
    Returns the accumulator and the per-tile stage token counts of this run.
    """
    model.eval()
    model.physical_pruning = True
    flop_mode = make_flop_counter()
    accumulator = TileAccumulator(tile_ids, model.prune_after_blocks, len(model.blocks), model.last_layer_fusion)
    generator = torch.Generator().manual_seed(seed)
    counts_per_tile: list[list[int]] = []
    previous_mode = model.routing_mode
    model.routing_mode = "entropy" if routing_mode == "random" else routing_mode
    try:
        for tile_index, (images, targets) in enumerate(
            tqdm(limited(loader, max_batches), total=num_batches(loader, max_batches), desc=desc, leave=False)
        ):
            images = renormalizer(images.to(device, non_blocking=True))
            targets = targets.to(device, non_blocking=True)
            kwargs: dict[str, Any] = {"tau": tau, "return_aux": True}
            if routing_mode == "random":
                order = torch.randperm(1024, generator=generator).to(device)
                masks = []
                for count in budget_from[tile_index]:
                    mask = torch.zeros(1, 1024, dtype=torch.bool, device=device)
                    mask[0, order[:count]] = True
                    masks.append(mask)
                kwargs["forced_keep_masks"] = masks
            gflops = None
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                if flop_mode is not None:
                    with flop_mode(display=False) as counter:
                        output = model(images, **kwargs)
                    gflops = counter.get_total_flops() / 1e9
                else:
                    output = model(images, **kwargs)
            masks_active = [(mask.detach() > 0.5).sum().item() for mask in output.stage_masks]
            counts_per_tile.append([int(c) for c in masks_active])
            ratios = [c / 1024.0 for c in masks_active]
            accumulator.add(output.logits, targets, ratios, gflops)
    finally:
        model.routing_mode = previous_mode
    return accumulator, counts_per_tile


@torch.no_grad()
def measure_real_latency(
    model: EntropyViTSegmenter,
    tiles: Tensor,
    tau: float,
    batch_size: int,
    warmup: int,
    repeats: int,
) -> Optional[float]:
    """ms/image over consecutive real test batches (AMP, synchronized, median of passes)."""
    count = tiles.shape[0] // batch_size
    if count == 0:
        return None
    model.eval()
    model.physical_pruning = True
    batches = [tiles[i * batch_size : (i + 1) * batch_size] for i in range(count)]
    with torch.amp.autocast("cuda"):
        for step in range(warmup):
            model(batches[step % count], tau=tau)
        torch.cuda.synchronize()
        passes = []
        for _ in range(repeats):
            start = time.perf_counter()
            for batch in batches:
                model(batch, tau=tau)
            torch.cuda.synchronize()
            passes.append(time.perf_counter() - start)
    return 1000.0 * statistics.median(passes) / (count * batch_size)


def collect_latency_tiles(loader: Any, renormalizer: ImageNetRenormalizer, device: torch.device, limit: Optional[int]) -> Tensor:
    tiles = []
    for index, (images, _) in enumerate(loader):
        if limit is not None and index >= limit:
            break
        tiles.append(renormalizer(images.to(device)))
    return torch.cat(tiles, dim=0)


def evaluate_test_suite(
    model: EntropyViTSegmenter,
    loader: Any,
    renormalizer: ImageNetRenormalizer,
    device: torch.device,
    options: argparse.Namespace,
    max_batches: Optional[int],
    latency_batch_sizes: Sequence[int],
    eval_taus: Sequence[float],
) -> dict[str, Any]:
    tile_ids = list(getattr(loader.dataset, "filenames", []))
    results: dict[str, Any] = {"tau_sweep": [], "ablations": {}}

    # (a) tau Pareto sweep with exact per-tile GFLOPs
    for tau in eval_taus:
        accumulator, _ = run_tiles(model, loader, renormalizer, device, tile_ids, max_batches, tau, desc=f"Test tau={tau:.1f}")
        results["tau_sweep"].append({"tau": float(tau), **accumulator.summary()})

    # Real-tile hardware latency (CUDA only)
    if device.type == "cuda":
        tiles = collect_latency_tiles(loader, renormalizer, device, 8 if options.smoke_test else None)
        warmup, repeats = (2, 1) if options.smoke_test else (max(15, options.latency_warmup), options.latency_repeats)
        # Cold-GPU guard: wake the clocks before the first (tau=0.0, B=1) timing row.
        model.eval()
        model.physical_pruning = True
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for _ in range(2 if options.smoke_test else 10):
                model(tiles[:1], tau=0.5)
        torch.cuda.synchronize()
        for entry in results["tau_sweep"]:
            entry["latency"] = {}
            for batch_size in latency_batch_sizes:
                ms = measure_real_latency(model, tiles, entry["tau"], batch_size, warmup, repeats)
                if ms is not None:
                    entry["latency"][f"batch_{batch_size}"] = {"ms_per_image": ms, "fps": 1000.0 / ms}
        dense = results["tau_sweep"][0]["latency"] if results["tau_sweep"] and results["tau_sweep"][0]["tau"] == 0.0 else None
        for entry in results["tau_sweep"]:
            for key, value in entry["latency"].items():
                if dense and key in dense:
                    value["speedup_vs_tau0"] = dense[key]["ms_per_image"] / value["ms_per_image"]
        results["latency_tiles"] = int(tiles.shape[0])
        del tiles
    else:
        LOGGER.warning("CUDA unavailable: skipping latency measurements")

    # (b) budget-matched control ablations and (c) per-tile records at the train tau
    entropy_acc, entropy_counts = run_tiles(
        model, loader, renormalizer, device, tile_ids, max_batches, options.train_tau, desc="Ablation entropy"
    )
    results["ablations"]["entropy"] = entropy_acc.summary()
    random_acc, _ = run_tiles(
        model, loader, renormalizer, device, tile_ids, max_batches, options.train_tau,
        routing_mode="random", budget_from=entropy_counts, seed=options.seed, desc="Ablation random",
    )
    results["ablations"]["random"] = random_acc.summary()
    inverted_acc, _ = run_tiles(
        model, loader, renormalizer, device, tile_ids, max_batches, options.train_tau,
        routing_mode="inverted_confidence", desc="Ablation inverted",
    )
    results["ablations"]["inverted_confidence"] = inverted_acc.summary()
    results["ablation_tau"] = options.train_tau
    results["per_tile"] = entropy_acc.records

    densities = np.array([r["gt_road_density_percent"] for r in entropy_acc.records])
    ratios = np.array([r["mean_active_ratio"] for r in entropy_acc.records])
    if len(densities) > 2 and densities.std() > 0 and ratios.std() > 0:
        results["pearson_r_density_vs_active_ratio"] = float(np.corrcoef(densities, ratios)[0, 1])
    else:
        results["pearson_r_density_vs_active_ratio"] = None
    return results


def print_test_summary(results: dict[str, Any], latency_batch_sizes: Sequence[int]) -> None:
    print("\n" + "=" * 118)
    print("Entropy ViT tau Pareto sweep (test tiles, physical pruning)")
    print("=" * 118)
    header = f"{'tau':>4} {'F1':>7} {'IoU':>7} {'BF1':>7} {'HD95':>7} {'active':>7} {'s1/s2/s3':>16} {'GFLOPs':>8}"
    for batch_size in latency_batch_sizes:
        header += f" {'B' + str(batch_size) + ' ms (x)':>14}"
    print(header)
    for row in results["tau_sweep"]:
        stages = "/".join(f"{r:.2f}" for r in row["active_ratio_per_stage"])
        line = (
            f"{row['tau']:>4.1f} {row['micro_f1']:>7.4f} {row['micro_iou']:>7.4f} {row['boundary_f1_mean']:>7.4f} "
            f"{row['hd95_median']:>7.2f} {row['mean_active_ratio']:>7.3f} {stages:>16} {row.get('mean_total_gflops', float('nan')):>8.2f}"
        )
        for batch_size in latency_batch_sizes:
            entry = row.get("latency", {}).get(f"batch_{batch_size}")
            line += f" {entry['ms_per_image']:>8.2f} ({entry.get('speedup_vs_tau0', float('nan')):.2f}x)" if entry else f" {'n/a':>14}"
        print(line)
    print("\n" + "=" * 90)
    print(f"Budget-matched ablations at tau={results['ablation_tau']}")
    print("=" * 90)
    print(f"{'routing':<22} {'F1':>7} {'IoU':>7} {'Prec':>7} {'Rec':>7} {'BF1':>7} {'HD95':>7} {'active':>7}")
    for name in ROUTING_ABLATIONS:
        row = results["ablations"][name]
        print(
            f"{name:<22} {row['micro_f1']:>7.4f} {row['micro_iou']:>7.4f} {row['precision']:>7.4f} {row['recall']:>7.4f} "
            f"{row['boundary_f1_mean']:>7.4f} {row['hd95_median']:>7.2f} {row['mean_active_ratio']:>7.3f}"
        )
    r = results.get("pearson_r_density_vs_active_ratio")
    print(f"\nPearson r (GT road density vs mean active ratio, {len(results['per_tile'])} tiles): " + (f"{r:.4f}" if r is not None else "n/a"))
    print("=" * 90)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(arguments: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=25, help="Total epochs (Phase A + Phase B)")
    parser.add_argument("--aux-warmup-epochs", type=int, default=3)
    parser.add_argument("--aux-warmup-lr", type=float, default=5e-3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--encoder-lr", type=float, default=5e-5, help="LR of the top ViT block, before LLRD")
    parser.add_argument("--decoder-lr", type=float, default=2e-4, help="LR for spatial_stem and decoder")
    parser.add_argument("--aux-lr", type=float, default=1e-3, help="LR for aux_heads in Phase B")
    parser.add_argument("--layer-decay", type=float, default=0.75)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Phase B linear warmup epochs")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--train-tau", type=float, default=0.5)
    parser.add_argument("--aux-weight", type=float, default=0.4)
    parser.add_argument("--sparsity-weight", type=float, default=0.01)
    parser.add_argument("--sparsity-ramp-epochs", type=int, default=5)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--prune-after-blocks", type=int, nargs="+", default=[2, 5, 8])
    parser.add_argument("--last-layer-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-spatial-stem", action="store_true", help="Ablation: stemless decoder")
    parser.add_argument("--backbone-name", default="vit_base_patch16_224.mae")
    parser.add_argument("--dense-checkpoint", default="checkpoints/dense_vit_best.pt")
    parser.add_argument("--no-warm-start", action="store_true", help="Do not load the dense checkpoint (uses pretrained MAE unless --no-pretrained)")
    parser.add_argument("--no-pretrained", action="store_true", help="With --no-warm-start: skip downloading pretrained weights")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (0 disables multiprocessing)")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--resume", type=str, default=None, help="Path to entropy_vit_last.pt")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for --eval-only (default: best)")
    parser.add_argument("--eval-taus", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--latency-repeats", type=int, default=3, help="Timed passes over the real test tiles per setting")
    parser.add_argument("--smoke-test", action="store_true", help="1 Phase A + 1 Phase B epoch of 2 batches, 2 val + 2 test batches, _smoke outputs")
    options = parser.parse_args(arguments)
    for name in ("epochs", "batch_size", "grad_accum_steps"):
        if getattr(options, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if options.aux_warmup_epochs < 0 or options.aux_warmup_epochs > options.epochs:
        parser.error("--aux-warmup-epochs must be in [0, --epochs]")
    if not 0.0 < options.layer_decay <= 1.0:
        parser.error("--layer-decay must be in (0, 1]")
    if options.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    return options


def args_to_record(options: argparse.Namespace) -> dict[str, Any]:
    return {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(options).items()}


def main(arguments: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    options = parse_args(arguments)
    smoke = options.smoke_test
    max_batches = 2 if smoke else None
    if smoke:
        options.epochs, options.aux_warmup_epochs = 2, 1
        options.eval_taus = [0.0, 0.5, 0.8]
        options.num_workers = 0
    latency_batch_sizes = (1, 4) if smoke else (1, 4, 8)
    tag = "entropy_vit_smoke" if smoke else "entropy_vit"
    best_path = CHECKPOINT_DIR / f"{tag}_best.pt"
    last_path = CHECKPOINT_DIR / f"{tag}_last.pt"
    history_path = RESULTS_DIR / f"{tag}_history.json"
    results_path = RESULTS_DIR / f"{tag}_test_results.json"

    seed_everything(options.seed, options.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Device: %s | smoke=%s | seed=%d", device, smoke, options.seed)

    # ---- resolve model settings (stem, stages, LLF) from a checkpoint when one is loaded ----
    source = options.resume or (options.checkpoint or str(best_path) if options.eval_only else None)
    use_spatial_stem = not options.no_spatial_stem
    warm_start = not options.no_warm_start and not options.eval_only and options.resume is None
    if source and Path(source).is_file():
        saved = torch.load(source, map_location="cpu", weights_only=True).get("args", {})
        if saved:
            use_spatial_stem = not saved.get("no_spatial_stem", False)
            options.prune_after_blocks = list(saved.get("prune_after_blocks", options.prune_after_blocks))
            options.last_layer_fusion = bool(saved.get("last_layer_fusion", options.last_layer_fusion))
            options.no_spatial_stem = not use_spatial_stem
    elif warm_start:
        dense_path = Path(options.dense_checkpoint)
        if not dense_path.is_file():
            raise FileNotFoundError(f"Dense checkpoint not found: {dense_path} (use --no-warm-start to train without it)")
        saved = torch.load(dense_path, map_location="cpu", weights_only=True).get("args", {})
        if saved:  # checkpoints from before the spatial stem existed have no "no_spatial_stem" key
            dense_stem = not saved.get("no_spatial_stem", True)
            if dense_stem != use_spatial_stem:
                LOGGER.warning("Dense checkpoint was trained with spatial_stem=%s; overriding the CLI value", dense_stem)
                use_spatial_stem = dense_stem
                options.no_spatial_stem = not dense_stem

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=options.batch_size, num_workers=options.num_workers,
        data_dir=options.data_dir, splits_dir=options.splits_dir,
    )
    _, _, test_loader = get_dataloaders(
        batch_size=1, num_workers=options.num_workers, data_dir=options.data_dir, splits_dir=options.splits_dir
    )
    LOGGER.info(
        "Split sizes: train=%d val=%d test=%d",
        len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset),
    )

    model = EntropyViTSegmenter(
        backbone_name=options.backbone_name,
        pretrained=(not warm_start and options.resume is None and not options.eval_only and options.no_warm_start and not options.no_pretrained),
        drop_path_rate=options.drop_path_rate,
        use_spatial_stem=use_spatial_stem,
        prune_after_blocks=tuple(options.prune_after_blocks),
        tau=options.train_tau,
        last_layer_fusion=options.last_layer_fusion,
    ).to(device)
    if warm_start:
        missing, unexpected = model.load_dense_checkpoint(options.dense_checkpoint, map_location="cpu")
        LOGGER.info("Warm start from %s (missing: %d aux_heads keys, unexpected: %d)", options.dense_checkpoint, len(missing), len(unexpected))
    renormalizer = ImageNetRenormalizer().to(device)
    criterion = BCEDiceLoss()
    args_record = args_to_record(options)

    if not options.eval_only:
        history: list[dict[str, Any]] = []
        best_val_f1 = float("-inf")
        start_epoch = 1
        resume_state = None
        if options.resume:
            resume_state = torch.load(options.resume, map_location=device, weights_only=True)
            model.load_state_dict(resume_state["model_state_dict"])
            start_epoch = int(resume_state["epoch"]) + 1
            best_val_f1 = float(resume_state["best_val_f1"])
            if history_path.is_file():
                history = [row for row in json.loads(history_path.read_text("utf-8")) if row["epoch"] < start_epoch]
            LOGGER.info("Resumed from %s at epoch %d (best val F1 %.5f)", options.resume, start_epoch, best_val_f1)

        phase_b_epochs = options.epochs - options.aux_warmup_epochs
        optimizer = scheduler = scaler = None
        active_phase = None

        def set_up_phase(phase: str, load_state: bool) -> None:
            nonlocal optimizer, scheduler, scaler, active_phase
            active_phase = phase
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            if phase == "A":
                freeze_all_but_aux(model)
                optimizer = build_phase_a_optimizer(model, options.aux_warmup_lr)
                scheduler = None
            else:
                unfreeze_all(model)
                optimizer = build_phase_b_optimizer(
                    model, options.encoder_lr, options.decoder_lr, options.aux_lr, options.weight_decay, options.layer_decay
                )
                scheduler = build_scheduler(optimizer, max(phase_b_epochs, 1), options.warmup_epochs)
            if load_state and resume_state is not None:
                optimizer.load_state_dict(resume_state["optimizer_state_dict"])
                if scheduler is not None and resume_state.get("scheduler_state_dict"):
                    scheduler.load_state_dict(resume_state["scheduler_state_dict"])
                scaler.load_state_dict(resume_state["scaler_state_dict"])

        for epoch in range(start_epoch, options.epochs + 1):
            phase = "A" if epoch <= options.aux_warmup_epochs else "B"
            if phase != active_phase:
                same_phase_as_checkpoint = resume_state is not None and resume_state.get("phase") == phase and epoch == start_epoch
                set_up_phase(phase, load_state=same_phase_as_checkpoint)
            started = time.perf_counter()
            lrs = current_lrs(optimizer)
            row: dict[str, Any] = {"epoch": epoch, "phase": "A_aux_warmup" if phase == "A" else "B_joint"}
            if phase == "A":
                train_loss = train_phase_a_epoch(
                    model, train_loader, renormalizer, optimizer, scaler, device, epoch, options.epochs,
                    options.grad_accum_steps, options.max_grad_norm, max_batches,
                )
                row.update(train_loss=train_loss, main_loss=None, aux_loss=train_loss, sparsity_loss=None, sparsity_weight=0.0)
            else:
                phase_b_epoch = epoch - options.aux_warmup_epochs
                weight = sparsity_weight_for(phase_b_epoch, options.sparsity_weight, options.sparsity_ramp_epochs)
                losses = train_phase_b_epoch(
                    model, train_loader, renormalizer, criterion, optimizer, scaler, device, epoch, options.epochs,
                    options, weight, max_batches,
                )
                row.update(
                    train_loss=losses["loss"], main_loss=losses["main"], aux_loss=losses["aux"],
                    sparsity_loss=losses["sparsity"], sparsity_weight=weight,
                )
            val = validate(model, val_loader, renormalizer, criterion, device, options.train_tau, f"Valid {epoch}/{options.epochs}", max_batches)
            if scheduler is not None:
                scheduler.step()
            row.update(
                val_tau=options.train_tau,
                val_loss=val["loss"], val_f1=val["f1_score"], val_iou=val["iou"],
                val_precision=val["precision"], val_recall=val["recall"],
                val_active_ratio=val["active_ratio"], val_active_ratio_per_stage=val["active_ratio_per_stage"],
                **lrs, epoch_seconds=time.perf_counter() - started,
            )
            history.append(row)
            write_json(history, history_path)
            improved = phase == "B" and val["f1_score"] > best_val_f1
            if improved:
                best_val_f1 = val["f1_score"]
            payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state_dict": scaler.state_dict(),
                "epoch": epoch,
                "phase": phase,
                "best_val_f1": best_val_f1,
                "args": args_record,
            }
            atomic_save(payload, last_path)
            if improved:
                atomic_save(payload, best_path)
            stages = "/".join(f"{r:.2f}" for r in val["active_ratio_per_stage"])
            LOGGER.info(
                "Epoch %d/%d [%s] | train=%.5f | val_loss=%.5f F1=%.5f IoU=%.5f P=%.5f R=%.5f | active=%.3f (%s) | %.0fs%s",
                epoch, options.epochs, phase, row["train_loss"], val["loss"], val["f1_score"], val["iou"],
                val["precision"], val["recall"], val["active_ratio"], stages, row["epoch_seconds"],
                " | new best" if improved else "",
            )

    # ---- held-out test evaluation ----
    checkpoint_path = Path(options.checkpoint) if options.checkpoint else best_path
    if not checkpoint_path.is_file() and not options.eval_only and last_path.is_file():
        LOGGER.warning("No best checkpoint (no Phase B epoch finished); evaluating %s", last_path)
        checkpoint_path = last_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    unfreeze_all(model)
    LOGGER.info("Evaluating %s (epoch %s) on the test split", checkpoint_path, state.get("epoch"))
    suite = evaluate_test_suite(
        model, test_loader, renormalizer, device, options, max_batches, latency_batch_sizes, options.eval_taus
    )
    encoder_count = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("decoder.", "spatial_stem.", "aux_heads.")))
    results = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": state.get("epoch"),
        "best_val_f1": state.get("best_val_f1"),
        "smoke_test": smoke,
        "train_tau": options.train_tau,
        "prune_after_blocks": list(model.prune_after_blocks),
        "last_layer_fusion": model.last_layer_fusion,
        "spatial_stem": use_spatial_stem,
        "evaluation_notes": (
            "Test metrics and GFLOPs are computed tile by tile (B=1) over every test tile, "
            "physical_pruning=True, AMP on CUDA. mean_total_gflops is the exact mean of "
            "FlopCounterMode totals per tile (gflops_tiles_counted tiles). Latency is the "
            "median of repeated passes over real test tiles at each batch size."
        ),
        **suite,
        "parameters_millions": {
            "encoder": encoder_count / 1e6,
            "aux_heads": sum(p.numel() for p in model.aux_heads.parameters()) / 1e6,
            "total": sum(p.numel() for p in model.parameters()) / 1e6,
        },
        "device": str(device),
        "args": args_record,
    }
    write_json(results, results_path)
    print_test_summary(results, latency_batch_sizes)
    LOGGER.info("Wrote %s", results_path)


if __name__ == "__main__":
    main()
