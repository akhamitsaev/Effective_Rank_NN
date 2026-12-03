"""ViT-Tiny per-block FFN sensitivity: validate whether ERank predicts pruning loss.

Run after run_vit.py completes baseline training. One block is narrowed at a
time by 25% or 50%, with the same L1 neuron selection and fine-tuning regime.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset

from experiments.stage_04_sensitivity.layer_sensitivity import spearman
from src.data.cifar10 import load_train_pickles
from experiments.stage_03_compression.run_compression import make_loaders
from experiments.stage_01_baseline.train import seed_everything
from src.models.vit_tiny import compressed_copy, model_parameters, model_widths
from experiments.stage_03_compression.run_vit import load_model, read_json, train_stage


def main():
    parser = argparse.ArgumentParser(description="ViT FFN rank prediction by single-block ablation")
    parser.add_argument("--vit-dir", type=Path, default=Path("runs/vit_tiny"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/vit_layer_sensitivity"))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.50])
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if any(not 0 < f < 1 for f in args.fractions) or args.finetune_epochs < 1:
        parser.error("Fractions must be in (0,1); finetune-epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    config_path = args.vit_dir / "config.json"
    baseline_path = args.vit_dir / "baseline" / "result.json"
    if not config_path.exists() or not baseline_path.exists():
        raise FileNotFoundError("Run run_vit.py baseline first")

    base_config = read_json(config_path)
    train_args = argparse.Namespace(**base_config)
    train_args.data_dir = Path(base_config["data_dir"])
    train_args.finetune_epochs = args.finetune_epochs
    split = torch.load(Path(base_config["split"]), map_location="cpu", weights_only=True)
    seed_everything(train_args.seed)
    images, labels = load_train_pickles(train_args.data_dir)
    _, val_loader = make_loaders(train_args, split, images, labels, device.type == "cuda")
    rank_loader = DataLoader(
        Subset(val_loader.dataset, range(train_args.rank_images)),
        batch_size=train_args.batch_size, num_workers=train_args.workers,
        pin_memory=device.type == "cuda", shuffle=False,
    )
    baseline = read_json(baseline_path)
    base = load_model(args.vit_dir / "baseline" / "best.pt")
    original_widths = model_widths(base)
    original_parameters = model_parameters(base)
    rank_by_layer = {r["layer"]: r for r in baseline["ranks"]}

    config = {"vit_dir": str(args.vit_dir), "fractions": args.fractions,
              "finetune_epochs": args.finetune_epochs}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved_config = args.output_dir / "config.json"
    if saved_config.exists() and read_json(saved_config) != config:
        raise ValueError("Existing experiment has different settings")
    saved_config.write_text(json.dumps(config, indent=2), encoding="utf-8")

    records = []
    for fraction in args.fractions:
        for index, original_width in enumerate(original_widths):
            widths = original_widths.copy()
            widths[index] = max(1, math.ceil(original_width * (1 - fraction)))
            name = f"blocks.{index}.ffn"
            stage_dir = args.output_dir / f"block_{index}_p{int(fraction * 100)}"
            model = compressed_copy(base, widths, random_filters=False)
            result = train_stage(train_args, model, stage_dir, "finetune",
                                 images, labels, split, rank_loader, device)
            ranks = rank_by_layer[name]
            rec = {
                "layer": name, "fraction": fraction,
                "width_before": original_width, "width_after": widths[index],
                "parameters": result["parameters"],
                "parameter_reduction_pct": round(
                    100 * (1 - result["parameters"] / original_parameters), 4),
                "rank_ratio_spatial": round(ranks["erank_spatial"] / original_width, 5),
                "rank_ratio_pooled": round(ranks["erank_pooled"] / original_width, 5),
                "accuracy_before_ft": result["before_accuracy"],
                "accuracy_after_ft": result["accuracy"],
                "accuracy_drop_before_ft": round(baseline["accuracy"] - result["before_accuracy"], 4),
                "accuracy_drop_after_ft": round(baseline["accuracy"] - result["accuracy"], 4),
            }
            records.append(rec)
            print(f"{name} {fraction:.0%}: "
                  f"before={result['before_accuracy']:.2f}%, "
                  f"after={result['accuracy']:.2f}%", flush=True)

            with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    summary = []
    for ax, method in zip(axes, ("spatial", "pooled")):
        for fraction in args.fractions:
            group = [r for r in records if r["fraction"] == fraction]
            xs = [r[f"rank_ratio_{method}"] for r in group]
            ys = [r["accuracy_drop_after_ft"] for r in group]
            rho = spearman(xs, ys)
            summary.append({"method": method, "fraction": fraction,
                            "spearman_rank_ratio_vs_accuracy_drop": round(rho, 4),
                            "n_layers": len(group)})
            ax.scatter(xs, ys, label=f"Pruned {fraction:.0%}; rho={rho:+.2f}")
        ax.axhline(0, color="gray", linestyle=":", linewidth=1)
        ax.set(title=method.capitalize(), xlabel=f"{method.capitalize()} ERank / FFN width",
               ylabel="Validation accuracy drop (percentage points)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "rank_predicts_layer_sensitivity.png", dpi=160)
    plt.close(fig)
    (args.output_dir / "correlations.json").write_text(json.dumps(summary, indent=2),
                                                       encoding="utf-8")
    print(f"Saved {args.output_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
