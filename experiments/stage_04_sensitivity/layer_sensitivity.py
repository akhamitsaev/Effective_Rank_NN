"""One-layer-at-a-time ResNet-20 compression to test ERank as a predictor.

Each of the nine internal conv1 widths is reduced by the same fraction
(25% or 50%). Weights are selected by the same L1 filter rule for every
layer; the only manipulated variable is *which* layer is narrowed.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.methods.compression import BLOCKS, FULL_WIDTHS, build_compressed_model, parameter_count
from src.data.cifar10 import load_train_pickles
from src.models.resnet20 import resnet20
from experiments.stage_03_compression.run_compression import train_model
from experiments.stage_01_baseline.train import seed_everything


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    unique, inverse, counts = np.unique(sorted_values, return_inverse=True, return_counts=True)
    offsets = np.cumsum(counts) - counts
    sorted_ranks = offsets[inverse] + (counts[inverse] + 1) / 2
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = sorted_ranks
    return ranks


def spearman(x, y):
    x, y = rankdata(x), rankdata(y)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    parser = argparse.ArgumentParser(description="ResNet layer-wise compression sensitivity")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/resnet20_15ep/best.pt"))
    parser.add_argument("--ranks", type=Path, default=Path("runs/rank_50ep/ranks.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/layer_sensitivity"))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.50])
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(not 0 < f < 1 for f in args.fractions) or args.finetune_epochs < 1:
        parser.error("Fractions must be between 0 and 1; finetune-epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    seed_everything(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    base = resnet20()
    base.load_state_dict(checkpoint["model_state_dict"])
    original_parameters = sum(p.numel() for p in base.parameters())
    initial_accuracy = float(checkpoint["best_val_accuracy"])
    with args.ranks.open(newline="", encoding="utf-8") as file:
        ranks = {r["layer"]: r for r in csv.DictReader(file)}
    split = torch.load(args.checkpoint.parent / "split.pt", map_location="cpu", weights_only=True)
    if int(split["seed"]) != args.seed:
        raise ValueError("Original split uses a different seed")

    jobs = []
    for fraction in args.fractions:
        for index, block in enumerate(BLOCKS):
            widths = FULL_WIDTHS.copy()
            widths[index] = max(1, math.ceil(widths[index] * (1 - fraction)))
            name = f"{block}.conv1"
            rank = ranks[name]
            jobs.append((fraction, index, name, widths, rank))
            print(f"{fraction:.0%} {name:20s}: {FULL_WIDTHS[index]} -> {widths[index]}")
    if args.dry_run:
        for _fraction, _index, _name, widths, _rank in jobs:
            candidate = build_compressed_model(base, widths, "spatial", args.seed)
            with torch.inference_mode():
                assert candidate(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
        print("Dry run passed")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    images, labels = load_train_pickles(args.data_dir)
    columns = ["layer", "fraction", "width_before", "width_after", "parameters",
               "parameter_reduction_pct", "rank_ratio_spatial", "rank_ratio_pooled",
               "erank_spatial", "erank_pooled", "accuracy_before_ft",
               "accuracy_after_ft", "accuracy_drop_before_ft", "accuracy_drop_after_ft"]
    results_path = args.output_dir / "results.csv"
    completed = {}
    if results_path.exists():
        with results_path.open(newline="", encoding="utf-8") as file:
            completed = {(r["layer"], float(r["fraction"])): r
                         for r in csv.DictReader(file)}
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for fraction, index, name, widths, rank in jobs:
            key = (name, fraction)
            if key in completed:
                writer.writerow(completed[key])
                file.flush()
                continue
            model = build_compressed_model(base, widths, "spatial", args.seed)
            output_dir = args.output_dir / f"{name.replace('.', '_')}_p{int(fraction * 100)}"
            seed_everything(args.seed)
            result = train_model(args, model, widths, "finetune", output_dir, device,
                                 images, labels, split)
            rec = {
                "layer": name, "fraction": fraction,
                "width_before": FULL_WIDTHS[index], "width_after": widths[index],
                "parameters": result["parameters"],
                "parameter_reduction_pct": round(
                    100 * (1 - result["parameters"] / original_parameters), 4),
                "rank_ratio_spatial": round(float(rank["erank_spatial"]) / FULL_WIDTHS[index], 5),
                "rank_ratio_pooled": round(float(rank["erank_pooled"]) / FULL_WIDTHS[index], 5),
                "erank_spatial": rank["erank_spatial"],
                "erank_pooled": rank["erank_pooled"],
                "accuracy_before_ft": result["before_accuracy"],
                "accuracy_after_ft": result["accuracy"],
                "accuracy_drop_before_ft": round(initial_accuracy - result["before_accuracy"], 4),
                "accuracy_drop_after_ft": round(initial_accuracy - result["accuracy"], 4),
            }
            writer.writerow(rec)
            file.flush()
            print(f"{name}, {fraction:.0%}: "
                  f"before={result['before_accuracy']:.2f}%, "
                  f"after={result['accuracy']:.2f}%", flush=True)
            del model

    with results_path.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, method in zip(axes, ("spatial", "pooled")):
        for fraction in args.fractions:
            group = [r for r in records if float(r["fraction"]) == fraction]
            xs = [float(r[f"rank_ratio_{method}"]) for r in group]
            ys = [float(r["accuracy_drop_after_ft"]) for r in group]
            if len(xs) < 2:
                continue
            rho = spearman(xs, ys)
            summary.append({"method": method, "fraction": fraction,
                            "spearman_rank_ratio_vs_accuracy_drop": round(rho, 4),
                            "n_layers": len(group)})
            ax.scatter(xs, ys, label=f"Prune {fraction:.0%}, rho={rho:+.2f}")
        ax.axhline(0, color="gray", linestyle=":", linewidth=1)
        ax.set(xlabel=f"{method.capitalize()} ERank / original width",
               ylabel="Validation accuracy drop (percentage points)",
               title=f"{method.capitalize()} ERank predictive check")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "rank_predicts_layer_sensitivity.png", dpi=160)
    plt.close(fig)
    (args.output_dir / "correlations.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {results_path} and rank_predicts_layer_sensitivity.png")


if __name__ == "__main__":
    main()
