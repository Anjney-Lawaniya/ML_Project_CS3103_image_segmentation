"""Verification and speedup profiler for the entropy-gated ViT (run before training).

Usage:
    python -m src.profile_entropy_vit
    python -m src.profile_entropy_vit --dense-checkpoint checkpoints/dense_vit_best.pt
    python -m src.profile_entropy_vit --skip-speed        # only the correctness stages

Four stages:
  1. Warm-start parity: dense checkpoint loaded into DenseViTSegmenter and
     EntropyViTSegmenter; at tau = 0 (eval, FP32) logits must match (< 1e-4).
  2. Train-path (masked) vs physical-path (sliced) equivalence, FP32 eval, with
     forced keep masks: B=1 at 30%, B=4 at 10/25/40/60% per sample, a 0% sample
     inside a batch, an all-0% batch, a progressive (shrinking) mask, and an
     entropy-routed case. Max abs logit difference must be < 1e-4.
  3. Training forward + backward on B=4 (CUDA AMP when available) with
     BCE+Dice, auxiliary and L1 sparsity losses; gradients must be finite and
     non-zero for the aux heads and all blocks. Prints peak VRAM on CUDA.
  4. Hardware sweep: total GFLOPs and wall-clock latency at B=1 and B=4 for a
     dense reference and forced keep ratios in blocks 3..10 (20 warmup + 100
     synchronized runs), printed as a markdown table.
Exits non-zero if a correctness stage fails.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import Tensor

from src.entropy_vit import EntropyViTSegmenter
from src.losses import BCEDiceLoss
from src.vit_host import IMAGE_SIZE, NUM_PATCHES, DenseViTSegmenter

TOLERANCE = 1e-4
WARMUP_ITERATIONS = 20
TIMED_ITERATIONS = 100
FAILURES: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}{(' | ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(label)


def build_models(options: argparse.Namespace, device: torch.device, use_stem: bool, **entropy_kwargs):
    dense = DenseViTSegmenter(
        backbone_name=options.backbone_name, pretrained=False, use_spatial_stem=use_stem
    ).to(device)
    entropy = EntropyViTSegmenter(
        backbone_name=options.backbone_name, pretrained=False, use_spatial_stem=use_stem, **entropy_kwargs
    ).to(device)
    return dense.eval(), entropy.eval()


def random_keep_mask(batch: int, ratios, device: torch.device) -> Tensor:
    """[B, 1024] bool mask with exactly round(ratio * 1024) active tokens per sample."""
    mask = torch.zeros(batch, NUM_PATCHES, dtype=torch.bool, device=device)
    for index, ratio in enumerate(ratios):
        count = int(round(ratio * NUM_PATCHES))
        mask[index, torch.randperm(NUM_PATCHES, device=device)[:count]] = True
    return mask


def nested_masks(batch: int, stage_ratios, device: torch.device) -> list[Tensor]:
    """One [B, 1024] mask per stage, each a subset of the previous (progressive pruning).

    stage_ratios: ratios per stage (e.g. [0.5, 0.3, 0.15]) shared by every sample,
    or a list of per-sample ratio lists per stage.
    """
    permutations = [torch.randperm(NUM_PATCHES, device=device) for _ in range(batch)]
    masks = []
    for ratio in stage_ratios:
        per_sample = list(ratio) if isinstance(ratio, (list, tuple)) else [ratio] * batch
        mask = torch.zeros(batch, NUM_PATCHES, dtype=torch.bool, device=device)
        for index, value in enumerate(per_sample):
            mask[index, permutations[index][: int(round(value * NUM_PATCHES))]] = True
        masks.append(mask)
    return masks


# --------------------------------------------------------------------------- #
# Stage 1
# --------------------------------------------------------------------------- #
def stage_warm_start(options: argparse.Namespace, device: torch.device) -> None:
    print("\n=== 1. Warm-start parity (tau = 0, eval, FP32) ===")
    path = Path(options.dense_checkpoint)
    use_stem = True
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        saved_args = state.get("args", {})
        use_stem = not saved_args.get("no_spatial_stem", True) if saved_args else True
        dense, entropy = build_models(options, device, use_stem)
        dense.load_state_dict(state["model_state_dict"])
        missing, unexpected = entropy.load_dense_checkpoint(str(path), map_location="cpu")
        check(
            all(key.startswith("aux_heads.") for key in missing) and not unexpected,
            "load_dense_checkpoint",
            f"missing={len(missing)} (aux_heads only), unexpected={len(unexpected)}, "
            f"checkpoint epoch={state.get('epoch')}, spatial_stem={use_stem}",
        )
    else:
        print(f"Checkpoint {path} not found: running the parity check with random weights instead.")
        dense, entropy = build_models(options, device, use_stem)
        result = entropy.load_state_dict(dense.state_dict(), strict=False)
        check(
            all(key.startswith("aux_heads.") for key in result.missing_keys) and not result.unexpected_keys,
            "state_dict keys match dense (only aux_heads missing)",
        )
    images = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad():
        reference = dense(images)
        for physical in (True, False):
            entropy.physical_pruning = physical
            difference = (reference - entropy(images, tau=0.0)).abs().max().item()
            check(difference < TOLERANCE, f"tau=0 parity (physical_pruning={physical})", f"max abs diff {difference:.2e}")
    parameters = sum(p.numel() for p in entropy.aux_heads.parameters())
    print(f"Aux head parameters: {parameters} ({parameters // len(entropy.aux_heads)} per stage)")


# --------------------------------------------------------------------------- #
# Stage 2
# --------------------------------------------------------------------------- #
@torch.no_grad()
def compare_paths(model: EntropyViTSegmenter, images: Tensor, label: str, **kwargs) -> None:
    model.physical_pruning = False
    masked = model(images, return_aux=True, **kwargs)
    model.physical_pruning = True
    physical = model(images, return_aux=True, **kwargs)
    difference = (masked.logits - physical.logits).abs().max().item()
    ratios = ", ".join(f"{r:.3f}" for r in physical.active_ratio_per_stage)
    check(
        difference < TOLERANCE,
        label,
        f"max abs diff {difference:.2e} | active ratio per stage [{ratios}] | mean {physical.mean_active_ratio:.3f}",
    )


def stage_equivalence(options: argparse.Namespace, device: torch.device) -> None:
    print("\n=== 2. Masked training path vs physical slicing path (eval, FP32) ===")
    _, entropy = build_models(options, device, True)
    entropy.eval()
    # Random weights keep every block's contribution non-trivial.
    with torch.no_grad():
        for head in entropy.aux_heads:
            torch.nn.init.normal_(head.weight, 0.0, 0.05)
    torch.manual_seed(options.seed)
    one = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    four = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)

    compare_paths(entropy, one, "B=1, 30% active", forced_keep_masks=random_keep_mask(1, [0.30], device))
    compare_paths(
        entropy, four, "B=4, 10/25/40/60% active (different counts per sample)",
        forced_keep_masks=random_keep_mask(4, [0.10, 0.25, 0.40, 0.60], device),
    )
    compare_paths(
        entropy, four, "B=4, one 0% sample inside the batch (0/25/40/60%)",
        forced_keep_masks=random_keep_mask(4, [0.0, 0.25, 0.40, 0.60], device),
    )
    compare_paths(entropy, four, "B=4, all samples 0% active", forced_keep_masks=random_keep_mask(4, [0.0] * 4, device))
    compare_paths(entropy, one, "B=1, 0% active", forced_keep_masks=random_keep_mask(1, [0.0], device))
    progressive = [random_keep_mask(4, [0.7] * 4, device) for _ in entropy.prune_after_blocks]
    compare_paths(entropy, four, "B=4, progressive masks (70% kept per stage)", forced_keep_masks=progressive)
    compare_paths(
        entropy, one, "B=1, progressive 50->30->15% (every stage drops tokens)",
        forced_keep_masks=nested_masks(1, [0.5, 0.3, 0.15], device),
    )
    compare_paths(
        entropy, four, "B=4, progressive 50->30->15%",
        forced_keep_masks=nested_masks(4, [0.5, 0.3, 0.15], device),
    )
    compare_paths(
        entropy, four, "B=4, heterogeneous progressive (empties out at stage 2 or 3)",
        forced_keep_masks=nested_masks(4, [[0.6, 0.4, 0.2, 0.1], [0.4, 0.2, 0.0, 0.05], [0.3, 0.0, 0.0, 0.0]], device),
    )
    compare_paths(
        entropy, one, "B=1, empties at stage 2 (30% -> 0% -> 0%)",
        forced_keep_masks=nested_masks(1, [0.3, 0.0, 0.0], device),
    )
    compare_paths(entropy, four, "B=4, entropy-routed, tau=0.7", tau=0.7)
    entropy.last_layer_fusion = False
    compare_paths(entropy, four, "B=4, entropy-routed, tau=0.7, last_layer_fusion=False", tau=0.7)
    entropy.last_layer_fusion = True

    # Sanity: pruning must actually change the output relative to dense.
    with torch.no_grad():
        entropy.physical_pruning = True
        dense_out = entropy(one, tau=0.0)
        pruned_out = entropy(one, forced_keep_masks=random_keep_mask(1, [0.30], device))
    drift = (dense_out - pruned_out).abs().max().item()
    check(drift > 0.0, "30% pruning changes the logits relative to dense (the test is sensitive)", f"max abs diff {drift:.2e}")


# --------------------------------------------------------------------------- #
# Stage 3
# --------------------------------------------------------------------------- #
def stage_backward(options: argparse.Namespace, device: torch.device) -> None:
    print(f"\n=== 3. Training forward + backward, STE gradient check (B={options.train_batch}) ===")
    _, model = build_models(options, device, True)
    model.train()
    with torch.no_grad():
        for head in model.aux_heads:
            torch.nn.init.normal_(head.weight, 0.0, 0.05)
    model.zero_grad(set_to_none=True)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    images = torch.randn(options.train_batch, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    roads = (torch.rand(options.train_batch, 1, IMAGE_SIZE, IMAGE_SIZE, device=device) > 0.9).float()
    criterion = BCEDiceLoss()
    with torch.amp.autocast("cuda", enabled=use_amp):
        output = model(images, tau=0.7, return_aux=True)
        main_loss = criterion(output.logits, roads)
        coarse_target = functional.avg_pool2d(roads, 16)  # [B, 1, 32, 32]
        aux_loss = sum(
            functional.binary_cross_entropy_with_logits(aux.float(), coarse_target) for aux in output.aux_logits
        ) / len(output.aux_logits)
        sparsity_loss = sum(mask.mean() for mask in output.stage_masks) / len(output.stage_masks)
        loss = main_loss + 0.2 * aux_loss + 0.01 * sparsity_loss
    loss.backward()
    ratios = ", ".join(f"{r:.3f}" for r in output.active_ratio_per_stage)
    print(
        f"loss {loss.item():.4f} (main {main_loss.item():.4f}, aux {float(aux_loss.detach()):.4f}, "
        f"sparsity {float(sparsity_loss.detach()):.4f}) | active ratio per stage [{ratios}]"
    )
    non_finite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    check(not non_finite, "all gradients finite", f"{non_finite[:3]}" if non_finite else "")

    def grad_norm(module: torch.nn.Module) -> float:
        return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)

    aux_norms = [grad_norm(head) for head in model.aux_heads]
    check(all(norm > 0 for norm in aux_norms), "aux_heads receive non-zero gradients", f"{[f'{n:.2e}' for n in aux_norms]}")
    dead = [i for i, block in enumerate(model.blocks) if grad_norm(block) == 0.0]
    check(not dead, "all 12 blocks receive non-zero gradients", f"zero-grad blocks: {dead}" if dead else "")
    check(grad_norm(model.spatial_stem) > 0 and grad_norm(model.decoder) > 0, "spatial stem and decoder receive gradients")
    if use_amp:
        print(f"Peak VRAM (AMP forward+backward, entropy-gated): {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB")
    else:
        print("Peak VRAM: CUDA unavailable, skipped (this stage ran in FP32 on CPU).")


# --------------------------------------------------------------------------- #
# Stage 4
# --------------------------------------------------------------------------- #
def measure_gflops(model: torch.nn.Module, device: torch.device, **kwargs) -> float | None:
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(image, **kwargs)
    return counter.get_total_flops() / 1e9


@torch.no_grad()
def measure_latency(model: torch.nn.Module, device: torch.device, batch: int, warmup: int, iterations: int, **kwargs) -> float:
    """Milliseconds per image, AMP, synchronized."""
    images = torch.randn(batch, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.amp.autocast("cuda"):
        for _ in range(warmup):
            model(images, **kwargs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            model(images, **kwargs)
        torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - start) / (iterations * batch)


def stage_speed(options: argparse.Namespace, device: torch.device) -> None:
    print("\n=== 4. Hardware speedup sweep (forced keep ratios in blocks 3..10) ===")
    dense, entropy = build_models(options, device, True)
    entropy.physical_pruning = True
    timed = device.type == "cuda"
    if not timed:
        print("CUDA unavailable: GFLOPs only, no latency.")
    warmup = 2 if options.quick else WARMUP_ITERATIONS
    iterations = 3 if options.quick else TIMED_ITERATIONS
    rows = []

    def row(name: str, model, kwargs_for_batch):
        gflops = measure_gflops(model, device, **kwargs_for_batch(1))
        latency = {}
        if timed:
            for batch in (1, 4):
                latency[batch] = measure_latency(model, device, batch, warmup, iterations, **kwargs_for_batch(batch))
        rows.append((name, gflops, latency))

    row("Dense ViT (reference)", dense, lambda batch: {})
    row("Entropy ViT, tau=0 (100%)", entropy, lambda batch: {"tau": 0.0})
    for ratio in options.keep_ratios:
        torch.manual_seed(options.seed)

        def forced(batch: int, ratio=ratio):
            return {"forced_keep_masks": random_keep_mask(batch, [ratio] * batch, device)}

        row(f"Entropy ViT, {int(round(100 * ratio))}% active", entropy, forced)

    def progressive(batch: int):
        return {"forced_keep_masks": nested_masks(batch, [0.5, 0.3, 0.15], device)}

    def heterogeneous(batch: int):
        ratios = [0.10, 0.25, 0.40, 0.60] if batch == 4 else [0.30] * batch
        return {"forced_keep_masks": random_keep_mask(batch, ratios, device)}

    torch.manual_seed(options.seed)
    row("Entropy ViT, progressive (50->30->15%)", entropy, progressive)
    row("Entropy ViT, heterogeneous (B=4: 10/25/40/60%, B=1: 30%)", entropy, heterogeneous)

    base_gflops = rows[0][1]
    base_latency = rows[0][2]
    header = "| Config | GFLOPs | B=1 ms/img | B=1 FPS | B=1 speedup | B=4 ms/img | B=4 FPS | B=4 speedup |"
    print(header)
    print("|" + "|".join(["---"] * 8) + "|")
    for name, gflops, latency in rows:
        flops_text = f"{gflops:.2f}" if gflops is not None else "n/a"
        cells = [name, flops_text]
        for batch in (1, 4):
            if batch in latency:
                ms = latency[batch]
                cells += [f"{ms:.2f}", f"{1000.0 / ms:.1f}", f"{base_latency[batch] / ms:.2f}x"]
            else:
                cells += ["n/a", "n/a", "n/a"]
        print("| " + " | ".join(cells) + " |")
    if base_gflops:
        print("\nFLOPs speedup vs dense: " + ", ".join(
            f"{name.replace('Entropy ViT, ', '')} {base_gflops / g:.2f}x" for name, g, _ in rows[2:] if g
        ))
    print("Latency uses AMP, a fixed precomputed mask (aux head, entropy and slicing overhead included), "
          f"{warmup} warmup + {iterations} synchronized runs.")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dense-checkpoint", default="checkpoints/dense_vit_best.pt")
    parser.add_argument("--backbone-name", default="vit_base_patch16_224.mae")
    parser.add_argument("--keep-ratios", type=float, nargs="+", default=[0.5, 0.3, 0.2, 0.1])
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--train-batch", type=int, default=4, help="Batch size of the backward check (spec: 4)")
    parser.add_argument("--skip-speed", action="store_true", help="Skip the hardware sweep")
    parser.add_argument("--quick", action="store_true", help="3 timed runs instead of 20 + 100 (debug only)")
    options = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    torch.manual_seed(options.seed)

    stage_warm_start(options, device)
    stage_equivalence(options, device)
    stage_backward(options, device)
    if not options.skip_speed:
        stage_speed(options, device)

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        sys.exit(1)
    print("All correctness checks passed.")


if __name__ == "__main__":
    main()
