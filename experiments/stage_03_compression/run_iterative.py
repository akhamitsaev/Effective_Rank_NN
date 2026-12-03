"""Iterative effective-rank compression of ResNet-20 on CIFAR-10.

At every step: narrow channels, fine-tune, remeasure effective ranks, and
compare against classical pruning at the same approximate parameter count.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.methods.compression import (BLOCKS, FULL_WIDTHS, build_compressed_model,
                         matched_l1_widths, matched_uniform_widths,
                         model_widths, parameter_count)
from src.methods.iteration_math import (compression_percent, convergence, next_widths,
                            rank_widths)
from src.data.cifar10 import load_train_pickles
from experiments.stage_02_rank_analysis.measure_rank import measure_model_ranks
from src.models.resnet20 import resnet20
from experiments.stage_03_compression.plot_results import plot_results
from experiments.stage_03_compression.run_compression import (count_flops, inference_time_ms, make_loaders,
                             train_model)
from experiments.stage_01_baseline.train import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Iterative ResNet-20 compression")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ranks", type=Path, required=True,
                        help="Initial ranks.csv obtained from the baseline checkpoint")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/iterative"))
    parser.add_argument("--methods", nargs="+", default=["spatial", "pooled"],
                        choices=["spatial", "pooled"])
    parser.add_argument("--baselines", nargs="*", default=["uniform", "random", "l1"],
                        choices=["uniform", "random", "l1"])
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=50,
                        help="Epochs for training every new architecture from scratch")
    parser.add_argument("--scratch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--one-shot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rank-images", type=int, default=5000,
                        help="Fixed validation subset for all rank measurements")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(value < 1 for value in (args.max_steps, args.finetune_epochs,
                                    args.epochs, args.batch_size)):
        parser.error("Steps, epochs, and batch size must be positive")
    if args.workers < 0 or args.rank_images < 2:
        parser.error("Workers must be nonnegative; rank-images must be at least 2")
    if len(set(args.methods)) != len(args.methods) or len(set(args.baselines)) != len(args.baselines):
        parser.error("Methods and baselines must be unique")
    return args


def read_initial_ranks(path: Path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    by_layer = {row["layer"]: row for row in rows}
    result = []
    for block, width in zip(BLOCKS, FULL_WIDTHS):
        row = by_layer[f"{block}.conv1"]
        if int(row["channels"]) != width:
            raise ValueError("Initial ranks do not belong to the full-width model")
        result.append({"layer": row["layer"], "channels": width,
                       "erank_spatial": float(row["erank_spatial"]),
                       "erank_pooled": float(row["erank_pooled"])})
    return result


def rank_values(rows, method):
    return [float(row[f"erank_{method}"]) for row in rows]


def estimated_limit(model, rows, method, original_parameters):
    targets = rank_widths(model_widths(model), rank_values(rows, method))
    remaining = parameter_count(model, targets)
    return {"target_widths": targets,
            "target_parameters": remaining,
            "estimated_limit_pct": round(compression_percent(remaining, original_parameters), 4),
            **convergence(model_widths(model), rank_values(rows, method))}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = resnet20(hidden_channels=checkpoint.get("hidden_channels"))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def previous_state(args, reference, method, step, baseline_model, initial_ranks):
    if step == 1:
        return baseline_model, initial_ranks
    previous_dir = args.output_dir / reference / method / f"step_{step - 1}"
    previous = read_json(previous_dir / "result.json")
    model = load_model(previous_dir / "finetune" / "best.pt")
    return model, previous["ranks_after_finetune"]


def run_stage(args, model, widths, stage, run_dir, device, images, labels,
              split, rank_loader):
    """Train once, then measure ranks on the best checkpoint."""
    stage_dir = run_dir / stage
    stage_file = stage_dir / "stage.json"
    if stage_file.exists():
        return read_json(stage_file)

    seed_everything(args.seed)
    if stage == "scratch":
        model = resnet20(hidden_channels=widths)
    result = train_model(args, model, widths, "finetune" if stage == "finetune"
                         else "scratch", stage_dir, device, images, labels, split)
    # train_model restores the best checkpoint before it returns.
    model = load_model(stage_dir / "best.pt").to(device)
    ranks, rank_accuracy = measure_model_ranks(model, rank_loader, device)
    result["ranks"] = ranks
    result["rank_validation_accuracy"] = round(rank_accuracy, 4)
    write_json(stage_file, result)
    print(f"    {stage}: best={result['accuracy']:.2f}%", flush=True)
    return result


def run_step(args, previous_model, previous_ranks, widths,
             reference, method, step, kind, device, images, labels, split,
             rank_loader, original_parameters, baseline_accuracy,
             reference_target_parameters):
    if kind == "one_shot":
        run_dir = args.output_dir / "one_shot" / reference
    else:
        run_dir = args.output_dir / reference / method / f"step_{step}"
    result_file = run_dir / "result.json"
    if result_file.exists():
        print(f"  Already completed: {run_dir}")
        return read_json(result_file)

    old_widths = model_widths(previous_model)
    if any(new > old for new, old in zip(widths, old_widths)):
        raise ValueError("An iterative step cannot regrow pruned channels")
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"  {reference}/{method} {kind} step {step}: "
          f"{old_widths} -> {widths}", flush=True)
    chosen_model = build_compressed_model(previous_model, widths, method, args.seed + step)
    finetune = run_stage(args, chosen_model, widths, "finetune", run_dir,
                         device, images, labels, split, rank_loader)
    scratch = None
    scratch_shared_with = None
    if args.scratch:
        # Random and Uniform have identical widths. Their scratch experiments
        # start from the same seed and contain no pruned weights, so one run
        # is sufficient when both methods are enabled.
        uniform_file = (args.output_dir / reference / "uniform" /
                        f"step_{step}" / "scratch" / "stage.json")
        if method == "random" and uniform_file.exists():
            uniform_result = read_json(uniform_file)
            if uniform_result["widths"] == widths:
                scratch = uniform_result
                scratch_shared_with = "uniform"
        if scratch is None:
            scratch = run_stage(args, None, widths, "scratch", run_dir,
                                device, images, labels, split, rank_loader)

    measured_model = load_model(run_dir / "finetune" / "best.pt")
    params = sum(p.numel() for p in measured_model.parameters())
    before = estimated_limit(previous_model, previous_ranks, reference,
                             original_parameters)
    after = estimated_limit(measured_model, finetune["ranks"], reference,
                            original_parameters)
    scratch_limit = (estimated_limit(measured_model, scratch["ranks"], reference,
                                     original_parameters) if scratch else None)
    previous_rank = rank_values(previous_ranks, reference)
    new_rank = rank_values(finetune["ranks"], reference)

    result = {
        "model": "ResNet-20", "reference": reference, "method": method,
        "kind": kind, "iteration": step, "seed": args.seed,
        "widths_before": old_widths, "widths": widths,
        "channels_removed": sum(a - b for a, b in zip(old_widths, widths)),
        "parameters": params,
        "reference_target_parameters": reference_target_parameters,
        "budget_difference_parameters": params - reference_target_parameters,
        "compression_total_pct": round(compression_percent(params, original_parameters), 4),
        "compression_step_pct": round(100 * (1 - params / parameter_count(previous_model, old_widths)), 4),
        "erank_limit_before_pct": before["estimated_limit_pct"],
        "erank_limit_after_pct": after["estimated_limit_pct"],
        "erank_limit_after_scratch_pct": (scratch_limit["estimated_limit_pct"]
                                          if scratch_limit else None),
        "remaining_to_erank_pct": round(100 * (params - after["target_parameters"])
                                        / original_parameters, 4),
        "remaining_channels": after["remaining_channels"],
        "max_layer_gap": after["max_layer_gap"],
        "stable_layers": after["stable_layers"],
        "converged": after["converged"],
        "rank_change_mean": round(sum(new - old for new, old in zip(new_rank, previous_rank))
                                  / len(new_rank), 4),
        "accuracy_before_ft": finetune["before_accuracy"],
        "accuracy_after_ft": finetune["accuracy"],
        "accuracy_scratch": scratch["accuracy"] if scratch else None,
        "accuracy_delta_baseline": round(finetune["accuracy"] - baseline_accuracy, 4),
        "baseline_accuracy": baseline_accuracy,
        "flops": finetune["flops"], "latency_ms": finetune["latency_ms"],
        "finetune_seconds": finetune["train_seconds"],
        "scratch_seconds": scratch["train_seconds"] if scratch else None,
        "finetune_epochs": args.finetune_epochs,
        "scratch_epochs": args.epochs if scratch else None,
        "scratch_shared_with": scratch_shared_with,
        "ranks_before": previous_ranks,
        "ranks_after_finetune": finetune["ranks"],
        "ranks_after_scratch": scratch["ranks"] if scratch else None,
    }
    write_json(result_file, result)
    print(f"    compression={result['compression_total_pct']:.2f}% "
          f"rank limit={result['erank_limit_after_pct']:.2f}% "
          f"stable layers={result['stable_layers']}/9 "
          f"fine-tune={result['accuracy_after_ft']:.2f}%", flush=True)
    return result


def create_tables(output_dir, baseline_metrics):
    """Regenerate CSVs from saved JSON: safe to restart after interruption."""
    records = [read_json(path) for path in output_dir.rglob("result.json")]
    records.sort(key=lambda item: (item["kind"], item["reference"],
                                   item["iteration"], item["method"]))
    if not records:
        return

    columns = ["model", "reference", "method", "kind", "iteration", "seed",
               "compression_step_pct", "compression_total_pct",
               "erank_limit_before_pct", "erank_limit_after_pct",
               "erank_limit_after_scratch_pct",
               "reference_target_parameters", "budget_difference_parameters",
               "remaining_to_erank_pct", "remaining_channels", "max_layer_gap",
               "stable_layers", "converged", "channels_removed", "rank_change_mean",
               "accuracy_before_ft", "accuracy_after_ft", "accuracy_scratch",
               "accuracy_delta_baseline", "scratch_shared_with",
               "parameters", "flops", "latency_ms", "finetune_epochs",
               "scratch_epochs", "finetune_seconds", "scratch_seconds",
               "baseline_accuracy", "widths_before", "widths"]
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for reference, limit in baseline_metrics["rank_limits"].items():
            writer.writerow({"model": "ResNet-20", "reference": reference,
                             "method": "original", "kind": "baseline", "iteration": 0,
                             "compression_step_pct": 0, "compression_total_pct": 0,
                             "erank_limit_after_pct": limit["estimated_limit_pct"],
                             "remaining_to_erank_pct": limit["estimated_limit_pct"],
                             "remaining_channels": limit["remaining_channels"],
                             "max_layer_gap": limit["max_layer_gap"],
                             "stable_layers": limit["stable_layers"],
                             "parameters": baseline_metrics["parameters"],
                             "flops": baseline_metrics["flops"],
                             "latency_ms": baseline_metrics["latency_ms"],
                             "accuracy_after_ft": baseline_metrics["accuracy"],
                             "baseline_accuracy": baseline_metrics["accuracy"]})
        for record in records:
            writer.writerow({key: record.get(key) for key in columns})

    layer_columns = ["reference", "method", "kind", "iteration", "stage",
                     "layer", "channels", "erank_spatial", "erank_pooled",
                     "rank_ratio_spatial", "rank_ratio_pooled", "gap_spatial",
                     "gap_pooled"]
    with (output_dir / "layers.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=layer_columns)
        writer.writeheader()
        for record in records:
            for stage, key in (("before", "ranks_before"),
                               ("after_finetune", "ranks_after_finetune"),
                               ("after_scratch", "ranks_after_scratch")):
                for row in record.get(key) or []:
                    channels = int(row["channels"])
                    writer.writerow({
                        "reference": record["reference"], "method": record["method"],
                        "kind": record["kind"], "iteration": record["iteration"],
                        "stage": stage, "layer": row["layer"], "channels": channels,
                        "erank_spatial": row["erank_spatial"],
                        "erank_pooled": row["erank_pooled"],
                        "rank_ratio_spatial": round(row["erank_spatial"] / channels, 4),
                        "rank_ratio_pooled": round(row["erank_pooled"] / channels, 4),
                        "gap_spatial": channels - min(channels, max(1, math.ceil(row["erank_spatial"]))),
                        "gap_pooled": channels - min(channels, max(1, math.ceil(row["erank_pooled"]))),
                    })
    plot_results(output_dir, baseline_metrics)


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    seed_everything(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    baseline_model = load_model(args.checkpoint)
    if model_widths(baseline_model) != FULL_WIDTHS:
        raise ValueError("The baseline checkpoint must have the original nine widths")
    initial_ranks = read_initial_ranks(args.ranks)
    original_params = parameter_count(baseline_model, FULL_WIDTHS)
    print(f"Baseline: {original_params:,} parameters | "
          f"accuracy={checkpoint['best_val_accuracy']:.2f}% | device={device}")

    if args.dry_run:
        for reference in args.methods:
            next_w = next_widths(FULL_WIDTHS, rank_values(initial_ranks, reference))
            target = parameter_count(baseline_model, next_w)
            print(f"  {reference}: {next_w}, "
                  f"compression={compression_percent(target, original_params):.2f}%")
            for method in [reference, *args.baselines]:
                widths = (next_w if method == reference else
                          matched_l1_widths(baseline_model, target) if method == "l1"
                          else matched_uniform_widths(baseline_model, target))
                candidate = build_compressed_model(baseline_model, widths, method, args.seed)
                with torch.inference_mode():
                    assert candidate(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
                print(f"    {method:8s}: {widths}, "
                      f"parameters={sum(p.numel() for p in candidate.parameters()):,}")
        print("Dry run passed. Rank must be remeasured after training for later steps.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    config = {**{key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
              "torch_version": str(torch.__version__), "device_used": str(device)}
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("An existing run uses different settings; choose a new --output-dir")
    write_json(config_path, config)

    split_path = args.checkpoint.parent / "split.pt"
    split = torch.load(split_path, map_location="cpu", weights_only=True)
    if split["seed"] != args.seed:
        raise ValueError("Use the same --seed as the baseline train/validation split")
    if args.rank_images > len(split["val_indices"]):
        raise ValueError("--rank-images exceeds the validation split size")
    images, labels = load_train_pickles(args.data_dir)
    _, validation_loader = make_loaders(args, split, images, labels,
                                        device.type == "cuda")
    if args.rank_images < len(split["val_indices"]):
        rank_dataset = Subset(validation_loader.dataset,
                              range(args.rank_images))
        rank_loader = DataLoader(rank_dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.workers,
                                 pin_memory=device.type == "cuda")
    else:
        rank_loader = validation_loader

    baseline_model = baseline_model.to(device)
    baseline_metrics = {"model": "ResNet-20", "accuracy": checkpoint["best_val_accuracy"],
                        "parameters": original_params,
                        "flops": count_flops(baseline_model, device),
                        "latency_ms": inference_time_ms(baseline_model, device),
                        "rank_limits": {method: estimated_limit(baseline_model,
                                         initial_ranks, method, original_params)
                                        for method in args.methods}}
    baseline_model = baseline_model.cpu()
    write_json(args.output_dir / "baseline.json", baseline_metrics)

    for reference in args.methods:
        print(f"\n=== {reference.upper()} effective rank ===", flush=True)
        for step in range(1, args.max_steps + 1):
            previous_model, previous_ranks = previous_state(
                args, reference, reference, step, baseline_model, initial_ranks)
            current_widths = model_widths(previous_model)
            current_rank = rank_values(previous_ranks, reference)
            if convergence(current_widths, current_rank)["converged"]:
                print(f"  Converged before iteration {step}. No further pruning.")
                break
            widths = next_widths(current_widths, current_rank)
            target_params = parameter_count(previous_model, widths)

            run_step(args, previous_model, previous_ranks, widths,
                     reference, reference, step, "iterative", device, images, labels,
                     split, rank_loader, original_params, baseline_metrics["accuracy"],
                     target_params)
            for method in args.baselines:
                comparison_model, comparison_ranks = previous_state(
                    args, reference, method, step, baseline_model, initial_ranks)
                if method == "l1":
                    comparison_widths = matched_l1_widths(comparison_model, target_params)
                else:
                    comparison_widths = matched_uniform_widths(comparison_model,
                                                              target_params)
                run_step(args, comparison_model, comparison_ranks,
                         comparison_widths, reference, method, step, "iterative",
                         device, images, labels, split, rank_loader, original_params,
                         baseline_metrics["accuracy"], target_params)
            create_tables(args.output_dir, baseline_metrics)

        if args.one_shot:
            full_widths = rank_widths(FULL_WIDTHS, rank_values(initial_ranks, reference))
            run_step(args, baseline_model, initial_ranks, full_widths,
                     reference, reference, 1, "one_shot", device, images, labels,
                     split, rank_loader, original_params, baseline_metrics["accuracy"],
                     parameter_count(baseline_model, full_widths))
            create_tables(args.output_dir, baseline_metrics)

    create_tables(args.output_dir, baseline_metrics)
    print(f"\nResults: {args.output_dir / 'results.csv'}")
    print(f"Layer ranks: {args.output_dir / 'layers.csv'}")


if __name__ == "__main__":
    main()
