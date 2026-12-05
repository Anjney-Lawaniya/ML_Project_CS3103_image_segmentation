"""Sanity check, FLOPs split and latency profiler for the dense ViT host.

Usage:
    python -m src.profile_vit_host [--pretrained] [--no-spatial-stem] [--drop-path-rate 0.1]
"""

from __future__ import annotations

import argparse
import time

import torch

from src.vit_host import IMAGE_SIZE, DenseViTSegmenter

WARMUP_ITERATIONS = 20
TIMED_ITERATIONS = 100


VRAM_LIMIT_GB = 8.0
VRAM_COMFORT_GB = 6.5  # leaves headroom for the CUDA context and the data loader
SHARE_TARGET_PERCENT = 96.0


def count_parameters(model: DenseViTSegmenter) -> tuple[float, float, float]:
    """Return (ViT encoder, spatial stem + decoder, total) parameters in millions."""
    stem_decoder = sum(p.numel() for p in model.stem_decoder_parameters())
    total = sum(p.numel() for p in model.parameters())
    return (total - stem_decoder) / 1e6, stem_decoder / 1e6, total / 1e6


def check_forward_backward(model: DenseViTSegmenter, device: torch.device) -> None:
    """Forward + backward under AMP on [4, 3, 512, 512]; verify shape and grads."""
    model.train()
    model.zero_grad(set_to_none=True)
    images = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        logits = model(images)
        loss = logits.float().mean()
    expected = (4, 1, IMAGE_SIZE, IMAGE_SIZE)
    if tuple(logits.shape) != expected:
        raise RuntimeError(f"Output shape {tuple(logits.shape)} != {expected}")
    loss.backward()
    non_finite = [
        name
        for name, p in model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    if non_finite:
        raise RuntimeError(f"Non-finite gradients in: {non_finite[:5]}")
    print(f"Forward/backward OK: output {tuple(logits.shape)}, all gradients finite")
    if missing:
        print(f"Note: {len(missing)} parameters received no gradient (e.g. {missing[:3]})")


def measure_flops(model: DenseViTSegmenter, device: torch.device) -> float | None:
    """ViT encoder vs spatial stem + decoder GFLOPs for one [1, 3, 512, 512] image.

    Returns the ViT encoder share in percent, or None if FLOPs are unavailable.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        print("FLOPs: torch.utils.flop_counter is unavailable; upgrade PyTorch (>= 2.1).")
        return None
    model.eval()
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as stem_counter:
            stem_features = model.forward_stem(image)
        with FlopCounterMode(display=False) as encoder_counter:
            spatial_tokens, _ = model.forward_encoder(image)
        with FlopCounterMode(display=False) as decoder_counter:
            model.forward_decoder(spatial_tokens, stem_features)
    stem_gflops = stem_counter.get_total_flops() / 1e9
    encoder_gflops = encoder_counter.get_total_flops() / 1e9
    decoder_gflops = decoder_counter.get_total_flops() / 1e9
    stem_decoder_gflops = stem_gflops + decoder_gflops
    total_gflops = encoder_gflops + stem_decoder_gflops
    share = 100.0 * encoder_gflops / total_gflops if total_gflops else float("nan")
    print(f"ViT Encoder GFLOPs:        {encoder_gflops:.2f}")
    print(f"Spatial Stem + Decoder:    {stem_decoder_gflops:.2f}  (stem {stem_gflops:.2f}, decoder {decoder_gflops:.2f})")
    print(f"Total GFLOPs:              {total_gflops:.2f}")
    print(f"ViT Encoder Share:         {share:.2f}%")
    print("(FLOPs counted as 2 per multiply-accumulate, FlopCounterMode convention)")
    return share


@torch.no_grad()
def benchmark_latency(model: DenseViTSegmenter, device: torch.device) -> None:
    """Wall-clock ms/image and FPS for batch sizes 1 and 4 (AMP on CUDA)."""
    if device.type != "cuda":
        print("Latency: CUDA is not available; skipping GPU benchmark.")
        return
    model.eval()
    for batch_size in (1, 4):
        images = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.amp.autocast("cuda"):
            for _ in range(WARMUP_ITERATIONS):
                model(images)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(TIMED_ITERATIONS):
                model(images)
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ms_per_image = 1000.0 * elapsed / (TIMED_ITERATIONS * batch_size)
        print(
            f"Batch {batch_size}: {ms_per_image:.2f} ms/image, "
            f"{1000.0 / ms_per_image:.1f} FPS"
        )


def measure_peak_memory(model: DenseViTSegmenter, device: torch.device) -> float | None:
    """Peak CUDA VRAM (GB) for a batch-4 AMP forward + backward pass."""
    if device.type != "cuda":
        print("Peak VRAM: CUDA is not available; skipping.")
        return None
    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    images = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.amp.autocast("cuda"):
        loss = model(images).float().mean()
    loss.backward()
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"Peak VRAM (batch 4, AMP forward+backward): {peak_gb:.2f} GB")
    return peak_gb


def report_checks(share: float | None, peak_gb: float | None) -> None:
    """Print PASS/FAIL lines for the ViT encoder share and the 8 GB VRAM budget."""
    if share is not None:
        verdict = "PASS" if share > SHARE_TARGET_PERCENT else "FAIL"
        print(f"[{verdict}] ViT Encoder Share {share:.2f}% (target > {SHARE_TARGET_PERCENT:.0f}%)")
    if peak_gb is not None:
        if peak_gb <= VRAM_COMFORT_GB:
            verdict = "PASS"
        elif peak_gb <= VRAM_LIMIT_GB:
            verdict = "TIGHT"
        else:
            verdict = "FAIL"
        print(
            f"[{verdict}] Peak VRAM {peak_gb:.2f} GB "
            f"(comfortable <= {VRAM_COMFORT_GB} GB, hard limit {VRAM_LIMIT_GB:.0f} GB)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Also download pretrained MAE weights to verify loading.",
    )
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument(
        "--no-spatial-stem",
        action="store_true",
        help="Profile the stemless host (ablation).",
    )
    parser.add_argument("--backbone-name", default="vit_base_patch16_224.mae")
    options = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = DenseViTSegmenter(
        backbone_name=options.backbone_name,
        pretrained=options.pretrained,
        drop_path_rate=options.drop_path_rate,
        use_spatial_stem=not options.no_spatial_stem,
    ).to(device)
    print(f"Spatial stem: {'on' if model.use_spatial_stem else 'off'} | drop_path_rate={options.drop_path_rate}")

    encoder_m, stem_decoder_m, total_m = count_parameters(model)
    print(
        f"Parameters: ViT Encoder {encoder_m:.2f}M | "
        f"Spatial Stem + Decoder {stem_decoder_m:.2f}M | Total {total_m:.2f}M"
    )
    check_forward_backward(model, device)
    share = measure_flops(model, device)
    benchmark_latency(model, device)
    peak_gb = measure_peak_memory(model, device)
    report_checks(share, peak_gb)


if __name__ == "__main__":
    main()
