"""Continue completed ERank compression with three stronger steps (6, 7, 8).

Each step removes 75%, 90%, then 100% of the current gap to rounded ERank.
After fine-tuning, the rank is measured again, so the target can change.
Run from the root of Effective_Rank_NN; earlier stages are not retrained.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset

from src.methods.compression import build_compressed_model, model_widths, parameter_count
from src.methods.iteration_math import rank_widths
from src.data.cifar10 import load_train_pickles
from experiments.stage_03_compression.run_compression import make_loaders
from experiments.stage_03_compression.run_iterative import (create_tables, previous_state, rank_values,
                           read_json, run_step, write_json)
from experiments.stage_01_baseline.train import seed_everything


STEP_FRACTIONS = {6: 0.75, 7: 0.90, 8: 1.00}


def aggressive_widths(widths, ranks, fraction):
    targets = rank_widths(widths, ranks)
    return [width - math.ceil((width - target) * fraction)
            for width, target in zip(widths, targets)]


def parse_args():
    parser = argparse.ArgumentParser(description="Continue ERank compression at steps 6-8")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/iterative"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("runs/resnet20_15ep"),
                        help="Directory holding the original split.pt")
    parser.add_argument("--methods", nargs="+", default=["spatial", "pooled"],
                        choices=["spatial", "pooled"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_trajectory_plot(output_dir, baseline):
    """Show old and new points on the same charts."""
    fig, ax = plt.subplots(figsize=(10, 6))
    width_fig, width_axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

    for pos, method in enumerate(("spatial", "pooled")):
        initial = baseline["rank_limits"][method]["estimated_limit_pct"]
        iters, actual, estimate = [0], [0.0], [initial]
        mean_channels, mean_ranks = [], []

        for step in range(1, 9):
            path = output_dir / method / method / f"step_{step}" / "result.json"
            if not path.is_file():
                continue
            item = read_json(path)
            iters.append(step)
            actual.append(item["compression_total_pct"])
            estimate.append(item["erank_limit_after_pct"])
            rows = item["ranks_after_finetune"]
            mean_channels.append(sum(r["channels"] for r in rows) / len(rows))
            mean_ranks.append(sum(r[f"erank_{method}"] for r in rows) / len(rows))

        ax.plot(iters, actual, marker="o", label=f"{method}: actual")
        ax.plot(iters, estimate, marker="x", linestyle="--",
                label=f"{method}: ERank estimate")

        a = width_axes[pos]
        if len(iters) > 1:
            first = read_json(output_dir / method / method / "step_1" / "result.json")
            initial_rows = first["ranks_before"]
            initial_channels = sum(r["channels"] for r in initial_rows) / len(initial_rows)
            initial_rank = sum(r[f"erank_{method}"] for r in initial_rows) / len(initial_rows)
            a.plot(iters, [initial_channels] + mean_channels, marker="o",
                   label="Accepted width")
            a.plot(iters, [initial_rank] + mean_ranks, marker="x",
                   linestyle="--", label="Measured ERank")
        a.set(title=method.capitalize(), xlabel="Iteration",
              ylabel="Mean across 9 layers")
        a.set_xticks(range(9))
        a.axvline(5, linestyle=":", color="gray", alpha=0.6)
        a.grid(alpha=0.3)
        a.legend()

    ax.axvline(5, linestyle=":", color="gray", alpha=0.6,
               label="Original experiment ended")
    ax.set(title="ERank compression: full trajectory (steps 0-8)",
           xlabel="Iteration", ylabel="Parameter reduction, %")
    ax.set_xticks(range(9))
    ax.grid(alpha=0.3)
    ax.legend()

    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    width_fig.tight_layout()
    fig.savefig(plots / "compression_full_0_8.png", dpi=160)
    width_fig.savefig(plots / "widths_vs_rank_full_0_8.png", dpi=160)
    plt.close(fig)
    plt.close(width_fig)


def main():
    args = parse_args()
    output = args.output_dir
    if not (output / "config.json").is_file() or not (output / "baseline.json").is_file():
        raise FileNotFoundError("Missing original config.json or baseline.json")
    original = read_json(output / "config.json")
    baseline = read_json(output / "baseline.json")

    # Reuse the exact original training configuration.
    args.batch_size = int(original["batch_size"])
    args.workers = int(original["workers"])
    args.seed = int(original["seed"])
    args.finetune_epochs = int(original["finetune_epochs"])
    args.epochs = int(original["epochs"])
    args.rank_images = int(original["rank_images"])
    args.data_dir = Path(original["data_dir"])
    args.scratch = False  # Already compared with scratch on steps 1-5.
    args.one_shot = False

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    seed_everything(args.seed)

    for method in args.methods:
        step5 = output / method / method / "step_5"
        if not (step5 / "result.json").is_file():
            raise FileNotFoundError(f"Missing step-5 result for {method}")
        if not (step5 / "finetune" / "best.pt").is_file():
            raise FileNotFoundError(f"Missing step-5 model for {method}")

    if args.dry_run:
        for method in args.methods:
            old_model, old_ranks = previous_state(args, method, method, 6, None, None)
            old_widths = model_widths(old_model)
            ranks = rank_values(old_ranks, method)
            targets = rank_widths(old_widths, ranks)
            widths = aggressive_widths(old_widths, ranks, STEP_FRACTIONS[6])
            candidate = build_compressed_model(old_model, widths, method, args.seed + 6)
            with torch.inference_mode():
                assert candidate(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
            print(f"{method}: old={old_widths} ERank target={targets} new={widths}")
            print(f"  parameters={sum(p.numel() for p in candidate.parameters()):,}")
        print("Dry run passed. Steps 7-8 depend on newly measured ranks.")
        return

    split_path = args.baseline_dir / "split.pt"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing original split: {split_path}")
    split = torch.load(split_path, map_location="cpu", weights_only=True)
    if int(split["seed"]) != args.seed:
        raise ValueError("Training split seed differs from the original experiment")
    if args.rank_images > len(split["val_indices"]):
        raise ValueError("rank-images exceeds validation size")

    continuation_file = output / "continuation_config.json"
    continuation_config = {
        "steps": {str(k): v for k, v in STEP_FRACTIONS.items()},
        "finetune_epochs": args.finetune_epochs,
        "batch_size": args.batch_size,
        "rank_images": args.rank_images,
        "seed": args.seed,
        "baseline_dir": str(args.baseline_dir),
    }
    if continuation_file.is_file():
        if read_json(continuation_file) != continuation_config:
            raise ValueError("Continuation settings changed; use original settings")
    else:
        write_json(continuation_file, continuation_config)

    images, labels = load_train_pickles(args.data_dir)
    _, rank_loader = make_loaders(args, split, images, labels, device.type == "cuda")
    if args.rank_images < len(split["val_indices"]):
        rank_loader = DataLoader(
            Subset(rank_loader.dataset, range(args.rank_images)),
            batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )

    for method in args.methods:
        print(f"\n=== {method.upper()} continuation (6-8) ===", flush=True)
        for step, fraction in STEP_FRACTIONS.items():
            previous, previous_ranks = previous_state(
                args, method, method, step, None, None
            )
            widths = model_widths(previous)
            ranks = rank_values(previous_ranks, method)
            if widths == rank_widths(widths, ranks):
                print(f"  Rounded ERank widths reached before step {step}.")
                break
            narrowed = aggressive_widths(widths, ranks, fraction)
            if narrowed == widths:
                print(f"  No smaller integer widths available for step {step}.")
                break

            print(f"  Step {step}: remove {fraction:.0%} of remaining gap", flush=True)
            result = run_step(
                args, previous, previous_ranks, narrowed, method, method,
                step, "iterative", device, images, labels, split, rank_loader,
                baseline["parameters"], baseline["accuracy"],
                parameter_count(previous, narrowed),
            )
            result["gap_fraction"] = fraction
            result["target_widths_before"] = rank_widths(widths, ranks)
            result["extra_continuation"] = True
            write_json(output / method / method / f"step_{step}" / "result.json",
                       result)
            create_tables(output, baseline)
            build_trajectory_plot(output, baseline)

    create_tables(output, baseline)
    build_trajectory_plot(output, baseline)
    print(f"\nResults: {output / 'results.csv'}")
    print(f"Full graph: {output / 'plots' / 'compression_full_0_8.png'}")
    print(f"Ranks/widths: {output / 'plots' / 'widths_vs_rank_full_0_8.png'}")


if __name__ == "__main__":
    main()
