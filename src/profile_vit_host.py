"""Sanity check, FLOPs split and latency profiler for the dense ViT host.

Usage:
    python -m src.profile_vit_host [--pretrained]
"""

from __future__ import annotations

import argparse
import time

import torch

from src.vit_host import IMAGE_SIZE, DenseViTSegmenter

WARMUP_ITERATIONS = 20
TIMED_ITERATIONS = 100


def count_parameters(model: DenseViTSegmenter) -> tuple[float, float, float]:
    """Return (encoder, decoder, total) parameter counts in millions."""
    decoder = sum(p.numel() for p in model.decoder.parameters())
    total = sum(p.numel() for p in model.parameters())
    return (total - decoder) / 1e6, decoder / 1e6, total / 1e6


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


def measure_flops(model: DenseViTSegmenter, device: torch.device) -> None:
    """Encoder/decoder GFLOPs for one [1, 3, 512, 512] image (FlopCounterMode)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        print("FLOPs: torch.utils.flop_counter is unavailable; upgrade PyTorch (>= 2.1).")
        return
    model.eval()
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as encoder_counter:
            spatial_tokens, _ = model.forward_encoder(image)
        with FlopCounterMode(display=False) as decoder_counter:
            model.forward_decoder(spatial_tokens)
    encoder_gflops = encoder_counter.get_total_flops() / 1e9
    decoder_gflops = decoder_counter.get_total_flops() / 1e9
    total_gflops = encoder_gflops + decoder_gflops
    share = 100.0 * encoder_gflops / total_gflops if total_gflops else float("nan")
    print(f"Encoder GFLOPs: {encoder_gflops:.2f}")
    print(f"Decoder GFLOPs: {decoder_gflops:.2f}")
    print(f"Total GFLOPs:   {total_gflops:.2f}")
    print(f"Encoder share:  {share:.1f}%")
    print("(FLOPs counted as 2 per multiply-accumulate, FlopCounterMode convention)")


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


def measure_peak_memory(model: DenseViTSegmenter, device: torch.device) -> None:
    """Peak CUDA VRAM (GB) for a batch-4 AMP forward + backward pass."""
    if device.type != "cuda":
        print("Peak VRAM: CUDA is not available; skipping.")
        return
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Also download pretrained MAE weights to verify loading.",
    )
    options = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = DenseViTSegmenter(pretrained=options.pretrained).to(device)

    encoder_m, decoder_m, total_m = count_parameters(model)
    print(f"Parameters: encoder {encoder_m:.2f}M | decoder {decoder_m:.2f}M | total {total_m:.2f}M")
    check_forward_backward(model, device)
    measure_flops(model, device)
    benchmark_latency(model, device)
    measure_peak_memory(model, device)


if __name__ == "__main__":
    main()
