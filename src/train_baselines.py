"""Modern pretrained comparison baselines: ConvNeXt-UNet and SegFormer-B2.

Run:  python -m src.train_baselines --model all
      python -m src.train_baselines --model convnext_unet
      python -m src.train_baselines --model segformer_b2 --eval-only
      python -m src.train_baselines --smoke-test            (both models, tiny)

Both models take the ImageNet-normalized [B, 3, 512, 512] tensor produced by
ImageNetRenormalizer and return raw [B, 1, 512, 512] logits, so they plug into
exactly the same data pipeline, BCEDiceLoss, micro metrics, topology metrics
(Boundary F1, HD95), FLOPs counter and latency protocol as the dense ViT and
the Entropy-ViT. Everything shared is imported, not copied.

Training recipe (identical for both models): AdamW (decay on weights only, no
decay on 1D bias/norm params), encoder LR 1e-4 / decoder LR 1e-3, per-epoch
linear warmup (3 epochs) then cosine to 1e-6, AMP, grad accumulation, grad clip.

Outputs per model <name>:
    checkpoints/<name>_best.pt, checkpoints/<name>_last.pt
    results/<name>_history.json, results/<name>_test_results.json
(`_smoke` is appended to <name> in --smoke-test mode.)
"""

from __future__ import annotations

import argparse
import gc
import logging
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from src.dataloaders import get_dataloaders
from src.losses import BCEDiceLoss
from src.train_vit import (
    CHECKPOINT_DIR,
    DEFAULT_SEED,
    RESULTS_DIR,
    ImageNetRenormalizer,
    atomic_save,
    build_scheduler,
    evaluate_test,
    seed_everything,
    train_one_epoch,
    validate,
    write_json,
)

LOGGER = logging.getLogger(__name__)

MODEL_NAMES = ("convnext_unet", "segformer_b2")
CONVNEXT_BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"
SEGFORMER_CHECKPOINT = "nvidia/mit-b2"
IMAGE_SIZE = 512


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )


class ConvNeXtDecoder(nn.Module):
    """U-Net / FPN style decoder fusing all four ConvNeXt stages.

    16x16 -> 32 -> 64 -> 128 (bilinear upsample + skip concat + Conv3x3-BN-GELU),
    then 128 -> 256 -> 512 (bilinear upsample + Conv3x3-BN-GELU) and a 1x1 head.
    """

    def __init__(self, channels: Sequence[int], widths: Sequence[int] = (256, 128, 64), tail: Sequence[int] = (32, 16)) -> None:
        super().__init__()
        c0, c1, c2, c3 = channels  # strides 4, 8, 16, 32
        self.fuse2 = conv_block(c3 + c2, widths[0])  # 16 -> 32
        self.fuse1 = conv_block(widths[0] + c1, widths[1])  # 32 -> 64
        self.fuse0 = conv_block(widths[1] + c0, widths[2])  # 64 -> 128
        self.up256 = conv_block(widths[2], tail[0])  # 128 -> 256
        self.up512 = conv_block(tail[0], tail[1])  # 256 -> 512
        self.head = nn.Conv2d(tail[1], 1, kernel_size=1)

    @staticmethod
    def _up(x: Tensor, size: Sequence[int] | int) -> Tensor:
        if isinstance(size, int):
            return functional.interpolate(x, scale_factor=size, mode="bilinear", align_corners=False)
        return functional.interpolate(x, size=tuple(size), mode="bilinear", align_corners=False)

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        f0, f1, f2, f3 = features  # [B,96,128,128] [B,192,64,64] [B,384,32,32] [B,768,16,16]
        x = self.fuse2(torch.cat([self._up(f3, f2.shape[-2:]), f2], dim=1))  # [B,256,32,32]
        x = self.fuse1(torch.cat([self._up(x, f1.shape[-2:]), f1], dim=1))  # [B,128,64,64]
        x = self.fuse0(torch.cat([self._up(x, f0.shape[-2:]), f0], dim=1))  # [B,64,128,128]
        x = self.up256(self._up(x, 2))  # [B,32,256,256]
        x = self.up512(self._up(x, 2))  # [B,16,512,512]
        return self.head(x)  # [B,1,512,512]


class ConvNeXtUNet(nn.Module):
    """ConvNeXt-Tiny (ImageNet-22k pretrained) encoder + lightweight U-Net decoder."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            CONVNEXT_BACKBONE, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3)
        )
        self.decoder = ConvNeXtDecoder(self.encoder.feature_info.channels())

    def forward(self, images: Tensor) -> Tensor:
        return self.decoder(self.encoder(images))  # [B, 1, H, W]


class SegFormerB2(nn.Module):
    """SegFormer-B2 (MiT-B2 backbone + fresh 1-class All-MLP head), logits upsampled to input size."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        try:  # lazy import: --model convnext_unet must work without `transformers`
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
        except ImportError as error:  # pragma: no cover
            raise ImportError("segformer_b2 needs `pip install transformers`") from error
        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                SEGFORMER_CHECKPOINT, num_labels=1, ignore_mismatched_sizes=True,
                use_kernels=False,
            )
        else:
            try:
                config = SegformerConfig.from_pretrained(SEGFORMER_CHECKPOINT, num_labels=1)
            except Exception as error:  # offline: build the published MiT-B2 config explicitly
                LOGGER.warning("Could not fetch %s config (%s); using the built-in MiT-B2 config", SEGFORMER_CHECKPOINT, type(error).__name__)
                config = SegformerConfig(
                    num_labels=1, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512],
                    num_attention_heads=[1, 2, 5, 8], sr_ratios=[8, 4, 2, 1],
                    patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2], mlp_ratios=[4, 4, 4, 4],
                    decoder_hidden_size=768,
                )
            self.model = SegformerForSemanticSegmentation(config)

    @property
    def encoder(self) -> nn.Module:
        return self.model.segformer  # parameter names "model.segformer.*"

    @property
    def decoder(self) -> nn.Module:
        return self.model.decode_head  # parameter names "model.decode_head.*"

    def forward(self, images: Tensor) -> Tensor:
        logits = self.model(pixel_values=images).logits  # [B, 1, H/4, W/4]
        return functional.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)


def build_model(name: str, pretrained: bool) -> nn.Module:
    if name == "convnext_unet":
        return ConvNeXtUNet(pretrained=pretrained)
    if name == "segformer_b2":
        return SegFormerB2(pretrained=pretrained)
    raise ValueError(f"Unknown model: {name}")


# --------------------------------------------------------------------------- #
# Optimizer
# --------------------------------------------------------------------------- #
def build_optimizer(model: nn.Module, encoder_lr: float, decoder_lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Four groups: {encoder, decoder} x {decay, no-decay (1D bias/norm params)}."""
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        is_encoder = id(parameter) in encoder_ids
        decays = parameter.ndim > 1
        groups.setdefault((is_encoder, decays), []).append(parameter)
    param_groups = []
    for (is_encoder, decays), params in sorted(groups.items()):
        param_groups.append({
            "params": params,
            "lr": encoder_lr if is_encoder else decoder_lr,
            "weight_decay": weight_decay if decays else 0.0,
            "is_encoder": is_encoder,
        })
    return torch.optim.AdamW(param_groups)


def group_lrs(optimizer: torch.optim.Optimizer) -> tuple[float, float]:
    encoder_lr = decoder_lr = float("nan")
    for group in optimizer.param_groups:
        if group["is_encoder"]:
            encoder_lr = group["lr"]
        else:
            decoder_lr = group["lr"]
    return encoder_lr, decoder_lr


# --------------------------------------------------------------------------- #
# Compute / latency (same protocol as train_entropy_vit.py)
# --------------------------------------------------------------------------- #
def measure_gflops(model: nn.Module, device: torch.device) -> float | None:
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        LOGGER.warning("torch.utils.flop_counter unavailable; skipping FLOPs (needs PyTorch >= 2.1)")
        return None
    model.eval()
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(image)
    return counter.get_total_flops() / 1e9


def collect_latency_tiles(loader: Any, renormalizer: ImageNetRenormalizer, device: torch.device, limit: int | None) -> Tensor:
    tiles = []
    for index, (images, _) in enumerate(loader):
        if limit is not None and index >= limit:
            break
        tiles.append(renormalizer(images.to(device)))
    return torch.cat(tiles, dim=0)


@torch.no_grad()
def measure_real_latency(model: nn.Module, tiles: Tensor, batch_size: int, warmup: int, repeats: int) -> float | None:
    """ms/image over consecutive real test batches (AMP, synchronized, median of passes)."""
    count = tiles.shape[0] // batch_size
    if count == 0:
        return None
    model.eval()
    batches = [tiles[i * batch_size : (i + 1) * batch_size] for i in range(count)]
    with torch.amp.autocast("cuda"):
        for step in range(warmup):
            model(batches[step % count])
        torch.cuda.synchronize()
        passes = []
        for _ in range(repeats):
            start = time.perf_counter()
            for batch in batches:
                model(batch)
            torch.cuda.synchronize()
            passes.append(time.perf_counter() - start)
    return 1000.0 * statistics.median(passes) / (count * batch_size)


def measure_latency(
    model: nn.Module, loader: Any, renormalizer: ImageNetRenormalizer, device: torch.device,
    batch_sizes: Sequence[int], smoke: bool, warmup: int, repeats: int,
) -> dict[str, Any] | None:
    if device.type != "cuda":
        LOGGER.warning("CUDA unavailable: skipping latency measurements")
        return None
    tiles = collect_latency_tiles(loader, renormalizer, device, 8 if smoke else None)
    model.eval()
    # Cold-GPU guard: 10 pre-warmup forwards (2 in smoke mode) at B=1 before any timing row.
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for _ in range(2 if smoke else 10):
            model(tiles[:1])
    torch.cuda.synchronize()
    warmup, repeats = (2, 1) if smoke else (max(15, warmup), repeats)
    result: dict[str, Any] = {}
    for batch_size in batch_sizes:
        ms = measure_real_latency(model, tiles, batch_size, warmup, repeats)
        if ms is not None:
            result[f"batch_{batch_size}"] = {"ms_per_image": ms, "fps": 1000.0 / ms}
    result["latency_tiles"] = int(tiles.shape[0])
    del tiles
    return result


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def fmt_latency(results: dict[str, Any], key: str) -> str:
    latency = results.get("latency") or {}
    entry = latency.get(key)
    return f"{entry['ms_per_image']:.2f} ({entry['fps']:.0f} FPS)" if entry else "n/a"


def print_summary(name: str, results: dict[str, Any]) -> None:
    test, params = results["test"], results["parameters_millions"]
    print("=" * 86)
    print(f"{name} | test tiles: {test['num_tiles']} | checkpoint epoch {results.get('checkpoint_epoch')}")
    print("=" * 86)
    print(f"  micro F1 {test['micro_f1']:.4f} | IoU {test['micro_iou']:.4f} | precision {test['precision']:.4f} | recall {test['recall']:.4f}")
    print(f"  boundary F1 (mean) {test['boundary_f1_mean']:.4f} | HD95 (median) {test['hd95_median']:.2f} px | HD95 valid tiles {test['hd95_valid_tiles']}")
    print(f"  params (M): encoder {params['encoder']:.2f} | decoder {params['decoder']:.2f} | total {params['total']:.2f}")
    gflops = results.get("gflops")
    print(f"  GFLOPs [1,3,512,512]: {gflops:.2f}" if gflops is not None else "  GFLOPs: n/a")
    for key in ("batch_1", "batch_4", "batch_8"):
        if results.get("latency") and key in results["latency"]:
            print(f"  latency {key.replace('_', ' ')}: {fmt_latency(results, key)} ms/img")
    print("=" * 86)


def print_side_by_side(all_results: dict[str, dict[str, Any]]) -> None:
    names = list(all_results)
    print("\n" + "=" * 86)
    print("Side-by-side comparison (test split)")
    print("=" * 86)
    print(f"{'metric':<26}" + "".join(f"{name:>26}" for name in names))
    rows = [
        ("micro F1", lambda r: f"{r['test']['micro_f1']:.4f}"),
        ("micro IoU", lambda r: f"{r['test']['micro_iou']:.4f}"),
        ("precision", lambda r: f"{r['test']['precision']:.4f}"),
        ("recall", lambda r: f"{r['test']['recall']:.4f}"),
        ("boundary F1", lambda r: f"{r['test']['boundary_f1_mean']:.4f}"),
        ("HD95 median (px)", lambda r: f"{r['test']['hd95_median']:.2f}"),
        ("params total (M)", lambda r: f"{r['parameters_millions']['total']:.2f}"),
        ("GFLOPs", lambda r: f"{r['gflops']:.2f}" if r.get("gflops") is not None else "n/a"),
        ("B=1 ms/img", lambda r: fmt_latency(r, "batch_1")),
        ("B=4 ms/img", lambda r: fmt_latency(r, "batch_4")),
        ("B=8 ms/img", lambda r: fmt_latency(r, "batch_8")),
    ]
    for label, getter in rows:
        print(f"{label:<26}" + "".join(f"{getter(all_results[n]):>26}" for n in names))
    print("=" * 86)


# --------------------------------------------------------------------------- #
# One model: train + evaluate
# --------------------------------------------------------------------------- #
def run_model(name: str, options: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    smoke = options.smoke_test
    max_batches = 2 if smoke else None
    epochs = 1 if smoke else options.epochs
    tag = f"{name}_smoke" if smoke else name
    best_path = CHECKPOINT_DIR / f"{tag}_best.pt"
    last_path = CHECKPOINT_DIR / f"{tag}_last.pt"
    history_path = RESULTS_DIR / f"{tag}_history.json"
    results_path = RESULTS_DIR / f"{tag}_test_results.json"

    seed_everything(options.seed, options.deterministic)
    # Fresh loaders per model so both baselines see the identical shuffle order.
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=options.batch_size, num_workers=0 if smoke else options.num_workers,
        data_dir=options.data_dir, splits_dir=options.splits_dir,
    )
    LOGGER.info("[%s] split sizes: train=%d val=%d test=%d", name, len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))

    fresh_run = not options.eval_only and options.resume is None
    model = build_model(name, pretrained=fresh_run and not options.no_pretrained).to(device)
    renormalizer = ImageNetRenormalizer().to(device)
    criterion = BCEDiceLoss()
    args_record = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(options).items()}

    if not options.eval_only:
        optimizer = build_optimizer(model, options.encoder_lr, options.decoder_lr, options.weight_decay)
        scheduler = build_scheduler(optimizer, epochs, options.warmup_epochs)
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
                import json

                history = [row for row in json.loads(history_path.read_text("utf-8")) if row["epoch"] < start_epoch]
            LOGGER.info("[%s] resumed from %s at epoch %d (best val F1 %.5f)", name, options.resume, start_epoch, best_val_f1)

        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            encoder_lr, decoder_lr = group_lrs(optimizer)
            train_loss = train_one_epoch(
                model, train_loader, renormalizer, criterion, optimizer, scaler, device,
                epoch, epochs, options.grad_accum_steps, options.max_grad_norm, max_batches,
            )
            val = validate(model, val_loader, renormalizer, criterion, device, f"Valid {epoch}/{epochs}", max_batches)
            scheduler.step()
            row = {
                "epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                "val_f1": val["f1_score"], "val_iou": val["iou"],
                "val_precision": val["precision"], "val_recall": val["recall"],
                "encoder_lr": encoder_lr, "decoder_lr": decoder_lr,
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
                "epoch": epoch, "best_val_f1": best_val_f1, "model_name": name, "args": args_record,
            }
            atomic_save(payload, last_path)
            if improved:
                atomic_save(payload, best_path)
            LOGGER.info(
                "[%s] epoch %d/%d | train=%.5f | val_loss=%.5f F1=%.5f IoU=%.5f P=%.5f R=%.5f | lr enc/dec=%.2e/%.2e | %.0fs%s",
                name, epoch, epochs, train_loss, val["loss"], val["f1_score"], val["iou"], val["precision"],
                val["recall"], encoder_lr, decoder_lr, row["epoch_seconds"], " | new best" if improved else "",
            )
        del optimizer, scheduler, scaler

    # ---- Held-out test evaluation ----
    checkpoint_path = Path(options.checkpoint) if options.checkpoint else best_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    LOGGER.info("[%s] evaluating %s (epoch %s) on the test split", name, checkpoint_path, state.get("epoch"))
    test = evaluate_test(model, test_loader, renormalizer, criterion, device, max_batches)
    gflops = measure_gflops(model, device)
    latency = measure_latency(
        model, test_loader, renormalizer, device,
        batch_sizes=(1, 4) if smoke else (1, 4, 8), smoke=smoke,
        warmup=options.latency_warmup, repeats=options.latency_repeats,
    )
    encoder_count = sum(p.numel() for p in model.encoder.parameters())
    decoder_count = sum(p.numel() for p in model.decoder.parameters())
    total_count = sum(p.numel() for p in model.parameters())
    results = {
        "model": name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": state.get("epoch"),
        "best_val_f1": state.get("best_val_f1"),
        "smoke_test": smoke,
        "test": test,
        "gflops": gflops,
        "latency": latency,
        "parameters_millions": {
            "encoder": encoder_count / 1e6, "decoder": decoder_count / 1e6, "total": total_count / 1e6,
        },
        "device": str(device),
        "args": args_record,
    }
    write_json(results, results_path)
    print_summary(name, results)
    LOGGER.info("[%s] wrote %s", name, results_path)
    del model, renormalizer, criterion, train_loader, val_loader, test_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[*MODEL_NAMES, "all"], default="all")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=2, help="Effective batch = batch-size x this")
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--decoder-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic algorithms (slower)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading pretrained weights")
    parser.add_argument("--resume", type=str, default=None, help="Path to a <model>_last.pt checkpoint (needs a single --model)")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; evaluate on test")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for --eval-only (needs a single --model; default: best)")
    parser.add_argument("--latency-warmup", type=int, default=20, help="Latency warmup iterations (at least 15 are always used)")
    parser.add_argument("--latency-repeats", type=int, default=3, help="Timed passes over the real test tiles per batch size")
    parser.add_argument("--smoke-test", action="store_true", help="1 epoch, 2 train / 2 val / 2 test batches, B=1/4 latency, _smoke outputs")
    options = parser.parse_args(arguments)
    for name in ("epochs", "batch_size", "grad_accum_steps"):
        if getattr(options, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if options.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if options.model == "all" and (options.resume or options.checkpoint):
        parser.error("--resume / --checkpoint are model specific: pass --model convnext_unet or --model segformer_b2")
    return options


def main(arguments: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    options = parse_args(arguments)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Device: %s | smoke=%s | seed=%d", device, options.smoke_test, options.seed)
    names = list(MODEL_NAMES) if options.model == "all" else [options.model]
    all_results: dict[str, dict[str, Any]] = {}
    for name in names:
        all_results[name] = run_model(name, options, device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(all_results) > 1:
        print_side_by_side(all_results)


if __name__ == "__main__":
    main()
