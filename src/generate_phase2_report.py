"""Phase 2 publication tables and figures. Zero training.

Run:  python -m src.generate_phase2_report
      python -m src.generate_phase2_report --skip-qualitative      (tables + fig1-3 only, no GPU)

Reads (never hardcodes Phase 2 numbers):
    results/dense_vit_test_results.json
    results/entropy_vit_test_results.json
    results/convnext_unet_test_results.json
    results/segformer_b2_test_results.json
Phase 1 reference rows come from Phase 1 result JSONs in results/ when they can
be parsed (file names containing "static" / "dynamic" and "unet"); otherwise the
verified Phase 1 constants below are used and the row is labelled
"(Phase 1 reference)".

Writes to --output-dir (default results/phase2_report):
    tables.md, tables.tex             Table 1 master comparison, Table 2 tau sweep, Table 3 ablation
    fig1_pareto_frontiers.png         F1 vs GFLOPs | F1 vs B=4 latency
    fig2_adaptive_compute_scatter.png GT road density vs mean active tokens, per tile
    fig3_ablation_and_funnel.png      budget-matched ablation | token pruning funnel
    fig4_qualitative_overlays.png     4x5 qualitative grid (needs checkpoints; --skip-qualitative to omit)

Per-tile records, the ablation and Pearson r are stored by the evaluation at
the ablation tau recorded in the Entropy-ViT results JSON (0.5 by default).
--tau selects the tau used for fig4 inference and for labels; if it differs
from the stored ablation tau a warning is printed and the stored one is used
for Table 3 and figures 2 and 3.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)

# Verified Phase 1 reference values (used only when no Phase 1 result JSON is found).
PHASE1_CONSTANTS = {
    "static": {"label": "Static U-Net (Phase 1 reference)", "f1": 0.61088, "iou": 0.43976, "gflops": 385.34},
    "dynamic": {"label": "Dynamic U-Net, tau=0.5 (Phase 1 reference)", "f1": 0.61561, "iou": 0.44468, "hd95": 62.83, "gflops": 234.89},
}

# Okabe-Ito colorblind-safe palette.
C_BLACK, C_ORANGE, C_SKY, C_GREEN = "#000000", "#E69F00", "#56B4E9", "#009E73"
C_YELLOW, C_BLUE, C_VERMILION, C_PURPLE = "#F0E442", "#0072B2", "#D55E00", "#CC79A7"

PHASE2_FILES = {
    "dense": "dense_vit_test_results.json",
    "entropy": "entropy_vit_test_results.json",
    "convnext": "convnext_unet_test_results.json",
    "segformer": "segformer_b2_test_results.json",
}
BATCH_KEYS = ("batch_1", "batch_4", "batch_8")
NA = "n/a"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def find_key(obj: Any, names: Sequence[str]) -> Optional[float]:
    """First numeric value for any of `names` found anywhere in a nested JSON object."""
    if isinstance(obj, dict):
        for name in names:
            if name in obj and isinstance(obj[name], (int, float)) and not isinstance(obj[name], bool):
                return float(obj[name])
        for value in obj.values():
            found = find_key(value, names)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_key(value, names)
            if found is not None:
                return found
    return None


def load_phase1(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Phase 1 rows: parsed from a result JSON when possible, else labelled constants."""
    rows: dict[str, dict[str, Any]] = {}
    phase2_names = set(PHASE2_FILES.values())
    candidates = [p for p in sorted(results_dir.glob("*.json")) if p.name not in phase2_names]
    for kind in ("static", "dynamic"):
        row = dict(PHASE1_CONSTANTS[kind])
        row["source"] = "constants"
        for path in candidates:
            lowered = path.name.lower()
            if kind in lowered and "unet" in lowered and "history" not in lowered:
                data = load_json(path)
                if not data:
                    continue
                parsed = {
                    "f1": find_key(data, ("micro_f1", "f1_score", "f1", "test_f1")),
                    "iou": find_key(data, ("micro_iou", "iou", "test_iou")),
                    "hd95": find_key(data, ("hd95_median", "hd95")),
                    "bf1": find_key(data, ("boundary_f1_mean", "boundary_f1", "bf1")),
                    "gflops": find_key(data, ("mean_total_gflops", "total_gflops", "gflops")),
                    "params": find_key(data, ("total", "total_params_millions")),
                }
                if parsed["f1"] is not None and parsed["iou"] is not None:
                    row.update({k: v for k, v in parsed.items() if v is not None})
                    row["label"] = f"{'Static' if kind == 'static' else 'Dynamic'} U-Net (Phase 1)"
                    row["source"] = path.name
                    break
        rows[kind] = row
    return rows


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def num(value: Optional[float], digits: int = 4) -> str:
    return NA if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def lat(latency: Optional[dict], key: str) -> str:
    entry = (latency or {}).get(key)
    if not entry:
        return NA
    return f"{entry['ms_per_image']:.2f} ({entry['fps']:.0f})"


def tex_escape(text: str) -> str:
    text = text.replace("\\", r"\textbackslash{}")
    for char in ("&", "%", "_", "#", "$"):
        text = text.replace(char, "\\" + char)
    text = text.replace("tau", r"$\tau$") if "tau" in text else text
    return text


def md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def tex_table(headers: Sequence[str], rows: Sequence[Sequence[str]], caption: str, label: str, size: str = "\\footnotesize") -> str:
    spec = "l" + "r" * (len(headers) - 1)
    out = ["\\begin{table*}[t]", "\\centering", size, f"\\caption{{{tex_escape_caption(caption)}}}", f"\\label{{{label}}}",
           "\\resizebox{\\textwidth}{!}{%", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
           " & ".join(tex_escape(h) for h in headers) + " \\\\", "\\midrule"]
    for row in rows:
        out.append(" & ".join(tex_escape(cell) for cell in row) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(out)


def tex_escape_caption(text: str) -> str:
    return tex_escape(text)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
def sweep_entry(entropy: dict, tau: float) -> Optional[dict]:
    for entry in entropy["tau_sweep"]:
        if abs(entry["tau"] - tau) < 1e-6:
            return entry
    return None


def baseline_point(data: dict, name: str, dense: bool = False) -> dict[str, Any]:
    test = data["test"]
    return {
        "name": name,
        "params": data["parameters_millions"]["total"],
        "f1": test["micro_f1"], "iou": test["micro_iou"], "bf1": test["boundary_f1_mean"], "hd95": test["hd95_median"],
        "gflops": data["compute"]["total_gflops"] if dense else data.get("gflops"),
        "latency": data.get("latency"),
    }


def entropy_point(entropy: dict, entry: dict) -> dict[str, Any]:
    return {
        "name": f"Entropy-ViT (tau={entry['tau']:g})",
        "params": entropy["parameters_millions"]["total"],
        "f1": entry["micro_f1"], "iou": entry["micro_iou"], "bf1": entry["boundary_f1_mean"], "hd95": entry["hd95_median"],
        "gflops": entry["mean_total_gflops"], "latency": entry.get("latency"),
    }


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def build_tables(models: dict[str, Any], phase1: dict, entropy: dict, ablation_tau: float) -> tuple[str, str]:
    # ---- Table 1 ----
    t1_headers = ["Model", "Params (M)", "F1", "IoU", "BF1", "HD95 (px)", "GFLOPs", "B=1 ms (FPS)", "B=4 ms (FPS)", "B=8 ms (FPS)"]
    t1_rows: list[list[str]] = []
    for kind in ("static", "dynamic"):
        row = phase1[kind]
        t1_rows.append([
            row["label"], num(row.get("params"), 2), num(row["f1"], 4), num(row["iou"], 4), num(row.get("bf1"), 4),
            num(row.get("hd95"), 2), num(row["gflops"], 2), NA, NA, NA,
        ])
    points = [
        baseline_point(models["segformer"], "SegFormer-B2"),
        baseline_point(models["convnext"], "ConvNeXt-Tiny U-Net"),
        baseline_point(models["dense"], "Dense ViT-B", dense=True),
    ]
    for tau in (0.3, 0.5, 0.7):
        entry = sweep_entry(entropy, tau)
        if entry:
            points.append(entropy_point(entropy, entry))
    for p in points:
        t1_rows.append([
            p["name"], num(p["params"], 2), num(p["f1"]), num(p["iou"]), num(p["bf1"]), num(p["hd95"], 2), num(p["gflops"], 2),
            lat(p["latency"], "batch_1"), lat(p["latency"], "batch_4"), lat(p["latency"], "batch_8"),
        ])
    t1_cap = ("Cross-architecture comparison on the 167 held-out test tiles. Phase 2 rows are loaded from the saved result JSONs; "
              "Phase 1 rows are reference values (see labels). Latency is ms/image with FPS in parentheses (CUDA AMP, real test tiles). "
              "Entropy-ViT GFLOPs are the exact per-tile mean.")

    # ---- Table 2 ----
    t2_headers = ["tau", "F1", "IoU", "BF1", "HD95 (px)", "Mean active", "s1", "s2", "s3", "GFLOPs",
                  "B=1 ms", "B=4 ms", "B=8 ms", "B=1 speedup", "B=4 speedup", "B=8 speedup"]
    t2_rows = []
    for e in entropy["tau_sweep"]:
        s = e["active_ratio_per_stage"]
        lt = e.get("latency", {})

        def ms(k: str) -> str:
            return f"{lt[k]['ms_per_image']:.2f}" if k in lt else NA

        def sp(k: str) -> str:
            return f"{lt[k]['speedup_vs_tau0']:.2f}x" if k in lt and "speedup_vs_tau0" in lt[k] else NA

        t2_rows.append([
            f"{e['tau']:.1f}", num(e["micro_f1"]), num(e["micro_iou"]), num(e["boundary_f1_mean"]), num(e["hd95_median"], 2),
            f"{100 * e['mean_active_ratio']:.1f}%", *[f"{100 * v:.1f}%" for v in s], num(e["mean_total_gflops"], 2),
            ms("batch_1"), ms("batch_4"), ms("batch_8"), sp("batch_1"), sp("batch_4"), sp("batch_8"),
        ])
    t2_cap = "Entropy-ViT tau sweep (physical pruning). s1, s2, s3 are active token ratios after blocks 2, 5 and 8. Speedups are relative to tau=0.0."

    # ---- Table 3 ----
    names = [("entropy", "Entropy (ours)"), ("random", "Random"), ("inverted_confidence", "Inverted confidence")]
    t3_headers = ["Routing", "F1", "IoU", "Precision", "Recall", "BF1", "HD95 (px)", "Mean active", "GFLOPs"]
    t3_rows = []
    for key, label in names:
        a = entropy["ablations"].get(key)
        if a:
            t3_rows.append([label, num(a["micro_f1"]), num(a["micro_iou"]), num(a["precision"]), num(a["recall"]),
                            num(a["boundary_f1_mean"]), num(a["hd95_median"], 2), f"{100 * a['mean_active_ratio']:.2f}%",
                            num(a["mean_total_gflops"], 2)])
    pearson = entropy.get("pearson_r_density_vs_active_ratio")
    pearson_text = f"Pearson r (GT road density vs mean active token ratio, N={len(entropy.get('per_tile', []))}): {num(pearson, 4)}"
    t3_cap = (f"Budget-matched routing ablation at tau={ablation_tau:g}: all three modes keep the same number of tokens per tile and stage. "
              f"{pearson_text}.")

    md = "\n\n".join([
        "# Phase 2 report tables", "",
        "## Table 1. Master cross-architecture comparison", t1_cap, md_table(t1_headers, t1_rows), "",
        "## Table 2. Entropy-ViT tau Pareto sweep", t2_cap, md_table(t2_headers, t2_rows), "",
        f"## Table 3. Budget-matched routing ablation (tau = {ablation_tau:g})", t3_cap, md_table(t3_headers, t3_rows), "",
        f"**{pearson_text}**", "",
    ])
    tex = "\n\n".join([
        "% Requires \\usepackage{booktabs,graphicx}",
        tex_table(t1_headers, t1_rows, t1_cap, "tab:master", "\\scriptsize"),
        tex_table(t2_headers, t2_rows, t2_cap, "tab:tausweep", "\\scriptsize"),
        tex_table(t3_headers, t3_rows, t3_cap, "tab:ablation"),
    ]) + "\n"
    return md, tex


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--", "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt


def fig1(plt, models, phase1, entropy, path: Path, dpi: int) -> None:
    sweep = sorted(entropy["tau_sweep"], key=lambda e: e["tau"])
    ent_gf = [e["mean_total_gflops"] for e in sweep]
    ent_f1 = [e["micro_f1"] for e in sweep]
    ent_l4 = [e.get("latency", {}).get("batch_4", {}).get("ms_per_image") for e in sweep]
    annotate = {0.0: (8, 8), 0.3: (8, 8), 0.5: (8, -14), 0.7: (8, 8)}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    singles = [
        ("Dense ViT-B", baseline_point(models["dense"], "Dense ViT-B", dense=True), C_BLACK, "s"),
        ("ConvNeXt-Tiny U-Net", baseline_point(models["convnext"], "x"), C_GREEN, "^"),
        ("SegFormer-B2", baseline_point(models["segformer"], "x"), C_VERMILION, "D"),
    ]
    # Left: F1 vs GFLOPs
    ax1.plot(ent_gf, ent_f1, "-o", color=C_BLUE, lw=2, ms=5, label="Entropy-ViT (tau sweep 0.0-0.9)", zorder=3)
    for e in sweep:
        for t, off in annotate.items():
            if abs(e["tau"] - t) < 1e-6:
                ax1.annotate(f"tau={t:g}", (e["mean_total_gflops"], e["micro_f1"]), textcoords="offset points", xytext=off,
                             fontsize=8.5, color=C_BLUE, arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.6))
    for label, p, color, marker in singles:
        ax1.scatter([p["gflops"]], [p["f1"]], s=90, color=color, marker=marker, label=label, zorder=4, edgecolor="white")
    ref = phase1["dynamic"]["f1"]
    ax1.axhline(ref, color="gray", ls="--", lw=1.3, label=f"Phase 1 Dynamic U-Net ({ref:.4f})")
    ax1.set_xlabel("Total GFLOPs per 512x512 tile")
    ax1.set_ylabel("Test micro-F1")
    ax1.set_title("Accuracy vs. compute")
    ax1.legend(loc="lower right", frameon=True)

    # Right: F1 vs B=4 latency
    pts = [(l, f) for l, f in zip(ent_l4, ent_f1) if l is not None]
    if pts:
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C_BLUE, lw=2, ms=5, label="Entropy-ViT (tau sweep 0.0-0.9)", zorder=3)
        for e in sweep:
            l4 = e.get("latency", {}).get("batch_4", {}).get("ms_per_image")
            for t, off in annotate.items():
                if l4 is not None and abs(e["tau"] - t) < 1e-6:
                    ax2.annotate(f"tau={t:g}", (l4, e["micro_f1"]), textcoords="offset points", xytext=off, fontsize=8.5, color=C_BLUE,
                                 arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.6))
    for label, p, color, marker in singles:
        l4 = (p["latency"] or {}).get("batch_4", {}).get("ms_per_image")
        if l4 is not None:
            ax2.scatter([l4], [p["f1"]], s=90, color=color, marker=marker, label=label, zorder=4, edgecolor="white")
    ax2.set_xlabel("Real GPU latency, batch 4 (ms/image, CUDA AMP)")
    ax2.set_ylabel("Test micro-F1")
    ax2.set_title("Accuracy vs. latency")
    ax2.legend(loc="center right", frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig2(plt, entropy, ablation_tau: float, path: Path, dpi: int) -> None:
    tiles = entropy["per_tile"]
    x = np.array([t["gt_road_density_percent"] for t in tiles])
    y = 100.0 * np.array([t["mean_active_ratio"] for t in tiles])
    f1 = np.array([t["tile_f1"] for t in tiles])
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float("nan")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    sc = ax.scatter(x, y, c=f1, cmap="viridis", s=34, edgecolor="white", linewidth=0.5, zorder=3)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Per-tile F1")
    if len(x) > 2:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, slope * xs + intercept, color=C_VERMILION, lw=2, label=f"OLS fit (slope {slope:.2f})", zorder=4)
        ax.legend(loc="lower right")
    ax.text(0.04, 0.95, f"Pearson r = {r:.3f}\nN = {len(x)} test tiles", transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray"))
    ax.set_xlabel("GT road density (% of pixels)")
    ax.set_ylabel(f"Mean active ViT tokens (%) at tau={ablation_tau:g}")
    ax.set_title("Content-adaptive compute: denser roads keep more tokens")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig3(plt, entropy, ablation_tau: float, path: Path, dpi: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    modes = [("entropy", "Entropy (Ours)", C_BLUE), ("random", "Random", C_ORANGE), ("inverted_confidence", "Inverted Confidence", C_VERMILION)]
    metrics = [("micro_f1", "Test micro-F1"), ("micro_iou", "Test micro-IoU"), ("boundary_f1_mean", "Boundary F1")]
    width = 0.26
    xs = np.arange(len(metrics))
    top = 0.0
    for i, (key, label, color) in enumerate(modes):
        a = entropy["ablations"].get(key)
        if not a:
            continue
        vals = [a[m] for m, _ in metrics]
        top = max(top, max(vals))
        bars = ax1.bar(xs + (i - 1) * width, vals, width, color=color, label=label, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8, rotation=0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([m[1] for m in metrics])
    ax1.set_ylim(0, top * 1.22)
    ax1.set_ylabel("Score")
    ax1.set_title(f"Budget-matched routing ablation (tau={ablation_tau:g})")
    ax1.legend(loc="upper center", ncol=3, frameon=True)

    labels = ["Blocks 0-2", "Blocks 3-5", "Blocks 6-8", "Blocks 9-10", "Block 11 (LLF)"]
    palette = [C_SKY, C_GREEN, C_ORANGE, C_VERMILION, C_PURPLE, C_BLUE]
    taus = [0.2, 0.3, 0.5, 0.7]
    for i, tau in enumerate(taus):
        entry = sweep_entry(entropy, tau)
        if not entry:
            continue
        s1, s2, s3 = entry["active_ratio_per_stage"]
        llf = 1.0 if entropy.get("last_layer_fusion", True) else s3
        ys = [100.0, 100 * s1, 100 * s2, 100 * s3, 100 * llf]
        ax2.plot(range(5), ys, "-o", color=palette[i], lw=2, ms=6, label=f"tau={tau:g}")
        ax2.annotate(f"{ys[3]:.0f}%", (3, ys[3]), textcoords="offset points", xytext=(16, -3), ha="left", fontsize=8, color=palette[i],
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(labels, rotation=15)
    ax2.set_ylim(-3, 108)
    ax2.set_ylabel("Active tokens (%)")
    ax2.set_title("Progressive halting and Last-Layer Fusion restoration")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.82), ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 4: qualitative grid (needs checkpoints; torch imported lazily)
# --------------------------------------------------------------------------- #
def select_tiles(per_tile: list[dict], percentiles: Sequence[float] = (10, 40, 70, 95)) -> list[dict]:
    order = sorted(per_tile, key=lambda t: t["gt_road_density_percent"])
    chosen = []
    for q in percentiles:
        index = int(round(q / 100.0 * (len(order) - 1)))
        chosen.append({**order[index], "percentile": q})
    return chosen


def overlay(rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, float]:
    """TP green, FP red, FN blue on a darkened RGB background. Returns (image, tile F1)."""
    out = rgb * 0.45
    tp, fp, fn = pred & gt, pred & ~gt, ~pred & gt
    for mask, color in ((tp, (0.0, 0.85, 0.2)), (fp, (0.95, 0.1, 0.1)), (fn, (0.15, 0.4, 1.0))):
        out[mask] = color
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    f1 = 1.0 if denom == 0 else float(2 * tp.sum() / denom)
    return out, f1


def fig4(plt, entropy: dict, tau: float, args: argparse.Namespace, path: Path, dpi: int) -> None:
    import torch
    from matplotlib.patches import Patch

    from src.dataloaders import get_dataloaders
    from src.entropy_vit import EntropyViTSegmenter
    from src.train_vit import ImageNetRenormalizer
    from src.transforms import TRAIN_MEAN, TRAIN_STD
    from src.vit_host import DenseViTSegmenter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dense_path, entropy_path = Path(args.dense_checkpoint), Path(args.entropy_checkpoint)
    for p in (dense_path, entropy_path):
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p} (use --skip-qualitative to omit figure 4)")

    def load(kind: str, p: Path):
        state = torch.load(p, map_location="cpu", weights_only=True)
        a = state.get("args", {})
        common = dict(
            backbone_name=a.get("backbone_name", "vit_base_patch16_224.mae"), pretrained=False,
            drop_path_rate=0.0, use_spatial_stem=not a.get("no_spatial_stem", False),
        )
        if kind == "dense":
            model = DenseViTSegmenter(**common)
        else:
            model = EntropyViTSegmenter(
                **common, prune_after_blocks=tuple(a.get("prune_after_blocks", (2, 5, 8))),
                last_layer_fusion=a.get("last_layer_fusion", True), tau=tau,
            )
        model.load_state_dict(state["model_state_dict"])
        return model.to(device).eval()

    dense, ent = load("dense", dense_path), load("entropy", entropy_path)
    ent.physical_pruning = True
    renorm = ImageNetRenormalizer().to(device)
    _, _, test_loader = get_dataloaders(batch_size=1, num_workers=0, data_dir=args.data_dir, splits_dir=args.splits_dir)
    dataset = test_loader.dataset
    index_of = {name: i for i, name in enumerate(dataset.filenames)}
    chosen = select_tiles(entropy["per_tile"])
    mean = np.array(TRAIN_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(TRAIN_STD, dtype=np.float32).reshape(1, 1, 3)
    halt_colors = np.array([(0.12, 0.12, 0.14), (0.0, 0.45, 0.85), (0.95, 0.6, 0.0), (1.0, 0.95, 0.1)], dtype=np.float32)

    fig, axes = plt.subplots(4, 5, figsize=(17, 14))
    titles = ["Satellite RGB", "Ground truth", "Dense ViT-B", f"Entropy-ViT (tau={tau:g})", "Active token map"]
    for row, rec in enumerate(chosen):
        image, mask = dataset[index_of[rec["tile_id"]]]
        raw = image.permute(1, 2, 0).numpy() * std + mean
        rgb = np.clip(raw, 0, 1).astype(np.float32)
        gt = (mask.squeeze().numpy() >= 0.5)
        x = renorm(image.unsqueeze(0).to(device))
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            dense_pred = torch.sigmoid(dense(x).float())[0, 0].cpu().numpy() >= 0.5
            out = ent(x, tau=tau, return_aux=True)
        ent_pred = torch.sigmoid(out.logits.float())[0, 0].cpu().numpy() >= 0.5
        masks = [m[0].float().cpu().numpy().reshape(32, 32) > 0.5 for m in out.stage_masks]
        m1, m2, m3 = masks
        halt = np.zeros((32, 32), dtype=np.int64)  # 0: halted after block 2
        halt[m1 & ~m2] = 1  # halted after block 5
        halt[m2 & ~m3] = 2  # halted after block 8
        halt[m3] = 3  # active through block 10
        halt_rgb = halt_colors[np.kron(halt, np.ones((16, 16), dtype=np.int64))]
        halt_img = 0.35 * rgb + 0.65 * halt_rgb
        dense_img, dense_f1 = overlay(rgb, dense_pred, gt)
        ent_img, ent_f1 = overlay(rgb, ent_pred, gt)
        active_pct = 100.0 * float(out.mean_active_ratio)
        cells = [
            (rgb, f"{titles[0]}\n{rec['tile_id']} | roads {rec['gt_road_density_percent']:.1f}% (p{rec['percentile']})"),
            (gt.astype(np.float32), titles[1]),
            (dense_img, f"{titles[2]} | F1 {dense_f1:.3f}"),
            (ent_img, f"{titles[3]} | F1 {ent_f1:.3f}"),
            (halt_img, f"{titles[4]} | {active_pct:.1f}% active"),
        ]
        for col, (img, title) in enumerate(cells):
            ax = axes[row, col]
            ax.imshow(img, cmap="gray" if col == 1 else None, vmin=0, vmax=1)
            ax.set_title(title, fontsize=8.5)
            ax.axis("off")
    handles = [
        Patch(color=(0, 0.85, 0.2), label="TP"), Patch(color=(0.95, 0.1, 0.1), label="FP"), Patch(color=(0.15, 0.4, 1.0), label="FN"),
        Patch(color=halt_colors[0], label="halted after block 2"), Patch(color=halt_colors[1], label="halted after block 5"),
        Patch(color=halt_colors[2], label="halted after block 8"), Patch(color=halt_colors[3], label="active through block 10"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=True)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(arguments: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="results/phase2_report")
    parser.add_argument("--tau", type=float, default=0.5, help="tau for fig4 inference and labels")
    parser.add_argument("--skip-qualitative", action="store_true", help="Skip fig4 (needs checkpoints)")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--dense-checkpoint", default="checkpoints/dense_vit_best.pt")
    parser.add_argument("--entropy-checkpoint", default="checkpoints/entropy_vit_best.pt")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--splits-dir", default="data/splits")
    return parser.parse_args(arguments)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(arguments)
    results_dir, out_dir = Path(args.results_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = {key: load_json(results_dir / name) for key, name in PHASE2_FILES.items()}
    missing = [PHASE2_FILES[k] for k, v in models.items() if v is None]
    if missing:
        LOGGER.error("Missing result JSON(s) in %s: %s", results_dir, ", ".join(missing))
        return 1
    entropy = models["entropy"]
    ablation_tau = float(entropy.get("ablation_tau", entropy.get("train_tau", 0.5)))
    if abs(ablation_tau - args.tau) > 1e-9:
        LOGGER.warning("Stored per-tile/ablation results are at tau=%g, not --tau=%g; Table 3 and figs 2-3 use tau=%g", ablation_tau, args.tau, ablation_tau)
    phase1 = load_phase1(results_dir)
    for kind, row in phase1.items():
        LOGGER.info("Phase 1 %s row source: %s", kind, row["source"])

    manifest: list[Path] = []
    md, tex = build_tables(models, phase1, entropy, ablation_tau)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    (out_dir / "tables.tex").write_text(tex, encoding="utf-8")
    manifest += [out_dir / "tables.md", out_dir / "tables.tex"]

    plt = setup_matplotlib()
    steps: list[tuple[str, Callable[[], None]]] = [
        ("fig1_pareto_frontiers.png", lambda: fig1(plt, models, phase1, entropy, out_dir / "fig1_pareto_frontiers.png", args.dpi)),
        ("fig2_adaptive_compute_scatter.png", lambda: fig2(plt, entropy, ablation_tau, out_dir / "fig2_adaptive_compute_scatter.png", args.dpi)),
        ("fig3_ablation_and_funnel.png", lambda: fig3(plt, entropy, ablation_tau, out_dir / "fig3_ablation_and_funnel.png", args.dpi)),
    ]
    if not args.skip_qualitative:
        steps.append(("fig4_qualitative_overlays.png", lambda: fig4(plt, entropy, args.tau, args, out_dir / "fig4_qualitative_overlays.png", args.dpi)))
    failed = []
    for name, step in steps:
        try:
            step()
            manifest.append(out_dir / name)
        except Exception as error:  # keep going so one failure does not lose the other assets
            LOGGER.error("%s failed: %s: %s", name, type(error).__name__, error)
            failed.append(name)

    print("\nPhase 2 report manifest")
    print("-" * 60)
    for path in manifest:
        print(f"  {path}  ({path.stat().st_size / 1024:.0f} KB)")
    if args.skip_qualitative:
        print("  (fig4_qualitative_overlays.png skipped)")
    if failed:
        print("  FAILED: " + ", ".join(failed))
    print("-" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
