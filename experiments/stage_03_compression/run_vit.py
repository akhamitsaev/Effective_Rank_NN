"""CIFAR-10 ViT-Tiny: training, ERank, iterative FFN pruning, controls and scratch.

One command runs the second-architecture experiment. Only FFN hidden neurons
are pruned (embedding and attention-head dimensions remain unchanged). All
runs use the original ResNet-20 45k/5k split and local CIFAR-10 pickles.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.methods.iteration_math import convergence, next_widths, rank_widths
from src.data.cifar10 import load_train_pickles
from experiments.stage_03_compression.run_compression import inference_time_ms, make_loaders
from experiments.stage_01_baseline.train import one_epoch, seed_everything
from src.models.vit_tiny import (DEFAULT_FFN, DEPTH, ViTTiny, approximate_flops,
                      compressed_copy, matched_l1_widths, matched_uniform_widths,
                      model_parameters, model_widths, parameters_at_widths)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_model(path, model, epoch, accuracy):
    torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                "best_val_accuracy": accuracy, "mlp_widths": model_widths(model)}, path)


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ViTTiny(state["mlp_widths"])
    model.load_state_dict(state["model_state_dict"])
    return model


class TokenSpectrum:
    """Incrementally measure ERank of N x H or (N * tokens) x H token matrices."""
    def __init__(self, channels, device):
        self.buffers = {}
        for mode in ("pooled", "spatial"):
            self.buffers[mode] = {
                "count": 0,
                "sum": torch.zeros(channels, dtype=torch.float64, device=device),
                "gram": torch.zeros(channels, channels, dtype=torch.float64, device=device),
            }

    def update(self, x):
        x = x.detach().float()
        for mode, matrix in (("pooled", x.mean(dim=1)),
                             ("spatial", x.reshape(-1, x.shape[-1]))):
            b = self.buffers[mode]
            b["count"] += matrix.shape[0]
            b["sum"] += matrix.sum(dim=0, dtype=torch.float64)
            b["gram"] += (matrix.T @ matrix).double()

    def rank(self, mode):
        b = self.buffers[mode]
        gram = b["gram"] - torch.outer(b["sum"], b["sum"]) / b["count"]
        gram = ((gram + gram.T) / 2).cpu()
        singular = torch.linalg.eigvalsh(gram).clamp_min(0).sqrt()
        total = singular.sum()
        if total <= 0:
            return 0.0
        p = singular / total
        p = p[p > 0]
        return float((-(p * p.log()).sum()).exp())


def measure_ranks(model, loader, device):
    model = model.to(device).eval()
    spectra = [TokenSpectrum(b.fc1.out_features, device) for b in model.blocks]
    handles = []
    for index, block in enumerate(model.blocks):
        handles.append(block.activation.register_forward_hook(
            lambda _layer, _input, output, idx=index: spectra[idx].update(output)
        ))
    correct, total = 0, 0
    try:
        with torch.inference_mode():
            for batch, target in loader:
                batch = batch.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                predicted = model(batch).argmax(dim=1)
                correct += (predicted == target).sum().item()
                total += target.shape[0]
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    for i, spectrum in enumerate(spectra):
        rows.append({"layer": f"blocks.{i}.ffn", "channels": model_widths(model)[i],
                     "erank_pooled": round(spectrum.rank("pooled"), 4),
                     "erank_spatial": round(spectrum.rank("spatial"), 4)})
    return rows, 100 * correct / total


def rank_numbers(rows, method):
    return [float(row[f"erank_{method}"]) for row in rows]


def limit(model, ranks, method, base_parameters):
    widths = model_widths(model)
    r = rank_numbers(ranks, method)
    target = rank_widths(widths, r)
    return {
        "estimated_limit_pct": round(
            100 * (1 - parameters_at_widths(model, target) / base_parameters), 4),
        "target_widths": target,
        **convergence(widths, r),
    }


def train_stage(args, model, stage_dir, mode, images, labels, split, rank_loader, device):
    stage_file = stage_dir / "stage.json"
    if stage_file.exists():
        return read_json(stage_file)
    seed_everything(args.seed)
    stage_dir.mkdir(parents=True, exist_ok=True)
    if mode == "scratch":
        model = ViTTiny(model_widths(model))
    model = model.to(device)
    train_loader, val_loader = make_loaders(args, split, images, labels, device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    before = one_epoch(model, val_loader, loss_fn, device,
                       use_amp=device.type == "cuda")["accuracy"]
    epochs = args.finetune_epochs if mode == "finetune" else args.epochs
    lr = args.finetune_lr if mode == "finetune" else args.lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda") if device.type == "cuda" else None
    best = before if mode == "finetune" else -1.0
    if mode == "finetune":
        save_model(stage_dir / "best.pt", model, 0, before)

    with (stage_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_accuracy", "val_accuracy"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            train = one_epoch(model, train_loader, loss_fn, device, optimizer,
                              scaler, use_amp=device.type == "cuda")
            val = one_epoch(model, val_loader, loss_fn, device,
                            use_amp=device.type == "cuda")
            scheduler.step()
            writer.writerow({"epoch": epoch, "train_accuracy": round(train["accuracy"], 4),
                             "val_accuracy": round(val["accuracy"], 4)})
            file.flush()
            if val["accuracy"] > best:
                best = val["accuracy"]
                save_model(stage_dir / "best.pt", model, epoch, best)
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(f"    {mode} {epoch}/{epochs}: val={val['accuracy']:.2f}%, "
                      f"best={best:.2f}%", flush=True)

    best_model = load_model(stage_dir / "best.pt").to(device)
    rows, rank_acc = measure_ranks(best_model, rank_loader, device)
    stage_result = {
        "mode": mode, "accuracy": round(best, 4), "before_accuracy": round(before, 4),
        "parameters": model_parameters(best_model), "flops": approximate_flops(best_model),
        "latency_ms": round(inference_time_ms(best_model, device), 4),
        "ranks": rows, "rank_validation_accuracy": round(rank_acc, 4),
        "epochs": epochs, "widths": model_widths(best_model),
    }
    save_json(stage_file, stage_result)
    del model, best_model, train_loader, val_loader
    return stage_result


def train_baseline(args, images, labels, split, rank_loader, device):
    folder = args.output_dir / "baseline"
    summary_path = folder / "result.json"
    if summary_path.exists():
        return read_json(summary_path)
    seed_everything(args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    model = ViTTiny().to(device)
    train_loader, val_loader = make_loaders(args, split, images, labels, device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda") if device.type == "cuda" else None
    rank_epochs = sorted(set([0, 1, 5, 10, 20, 30, 40, args.epochs]))
    best = -1.0
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as hist, \
         (folder / "rank_epochs.csv").open("w", newline="", encoding="utf-8") as ranks_file:
        history_writer = csv.DictWriter(hist, fieldnames=["epoch", "train_accuracy", "val_accuracy"])
        rank_writer = csv.DictWriter(ranks_file, fieldnames=[
            "epoch", "rank_validation_accuracy", "layer", "channels",
            "erank_spatial", "erank_pooled"])
        history_writer.writeheader()
        rank_writer.writeheader()

        def log_ranks(epoch):
            rows, rank_accuracy = measure_ranks(model, rank_loader, device)
            for row in rows:
                rank_writer.writerow({"epoch": epoch,
                                      "rank_validation_accuracy": round(rank_accuracy, 4), **row})
            ranks_file.flush()
            print(f"  ERank epoch {epoch}: val subset={rank_accuracy:.2f}%", flush=True)

        if 0 in rank_epochs:
            log_ranks(0)
        for epoch in range(1, args.epochs + 1):
            train = one_epoch(model, train_loader, loss_fn, device, optimizer,
                              scaler, use_amp=device.type == "cuda")
            val = one_epoch(model, val_loader, loss_fn, device,
                            use_amp=device.type == "cuda")
            scheduler.step()
            history_writer.writerow({"epoch": epoch, "train_accuracy": round(train["accuracy"], 4),
                                     "val_accuracy": round(val["accuracy"], 4)})
            hist.flush()
            if val["accuracy"] > best:
                best = val["accuracy"]
                save_model(folder / "best.pt", model, epoch, best)
            if epoch in rank_epochs:
                log_ranks(epoch)
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(f"  baseline epoch {epoch}/{args.epochs}: "
                      f"val={val['accuracy']:.2f}%, best={best:.2f}%", flush=True)
    model = load_model(folder / "best.pt").to(device)
    ranks, accuracy = measure_ranks(model, rank_loader, device)
    result = {
        "model": "ViT-Tiny", "accuracy": round(best, 4),
        "parameters": model_parameters(model), "flops": approximate_flops(model),
        "latency_ms": round(inference_time_ms(model, device), 4),
        "ranks": ranks,
        "rank_limits": {
            method: limit(model, ranks, method, model_parameters(model))
            for method in ("spatial", "pooled")
        },
    }
    save_json(summary_path, result)
    return result


def last_state(args, reference, method, step):
    if step == 1:
        prior = args.output_dir / "baseline"
        return load_model(prior / "best.pt"), read_json(prior / "result.json")["ranks"]
    prior = args.output_dir / reference / method / f"step_{step - 1}"
    result = read_json(prior / "result.json")
    return load_model(prior / "finetune" / "best.pt"), result["ranks_after_finetune"]


def run_job(args, reference, method, step, kind, widths, source_model, source_ranks,
            baseline, data, labels, split, rank_loader, device, target_parameters):
    folder = (args.output_dir / "one_shot" / reference if kind == "one_shot"
              else args.output_dir / reference / method / f"step_{step}")
    result_path = folder / "result.json"
    if result_path.exists():
        return read_json(result_path)
    old_widths = model_widths(source_model)
    print(f"  {reference}/{method} {kind} {step}: {old_widths} -> {widths}", flush=True)
    smaller = compressed_copy(source_model, widths, method == "random", args.seed)
    finetune = train_stage(args, smaller, folder / "finetune", "finetune",
                           data, labels, split, rank_loader, device)
    scratch = None
    if args.scratch and (kind == "one_shot" or step in args.scratch_steps):
        scratch = train_stage(args, smaller, folder / "scratch", "scratch",
                              data, labels, split, rank_loader, device)
    rank_limit_before = limit(source_model, source_ranks, reference,
                              baseline["parameters"])
    rank_limit_after = limit(smaller, finetune["ranks"], reference,
                             baseline["parameters"])
    parameters = finetune["parameters"]
    record = {
        "model": "ViT-Tiny", "reference": reference, "method": method,
        "kind": kind, "iteration": step, "seed": args.seed,
        "parameters": parameters, "flops": finetune["flops"],
        "latency_ms": finetune["latency_ms"],
        "accuracy_before_ft": finetune["before_accuracy"],
        "accuracy_after_ft": finetune["accuracy"],
        "accuracy_scratch": scratch["accuracy"] if scratch else None,
        "accuracy_delta_baseline": round(finetune["accuracy"] - baseline["accuracy"], 4),
        "compression_total_pct": round(
            100 * (1 - parameters / baseline["parameters"]), 4),
        "compression_step_pct": round(
            100 * (1 - parameters / model_parameters(source_model)), 4),
        "erank_limit_before_pct": rank_limit_before["estimated_limit_pct"],
        "erank_limit_after_pct": rank_limit_after["estimated_limit_pct"],
        "remaining_to_erank_pct": round(rank_limit_after["estimated_limit_pct"] -
                                         100 * (1 - parameters / baseline["parameters"]), 4),
        "remaining_channels": rank_limit_after["remaining_channels"],
        "stable_layers": rank_limit_after["stable_layers"],
        "max_layer_gap": rank_limit_after["max_layer_gap"],
        "converged": rank_limit_after["converged"],
        "reference_target_parameters": target_parameters,
        "budget_difference_parameters": parameters - target_parameters,
        "widths_before": old_widths,
        "widths": widths,
        "ranks_before": source_ranks,
        "ranks_after_finetune": finetune["ranks"],
        "ranks_after_scratch": scratch["ranks"] if scratch else None,
        "finetune_epochs": args.finetune_epochs,
        "scratch_epochs": args.epochs if scratch else None,
    }
    save_json(result_path, record)
    return record


def create_reports(output):
    baseline = read_json(output / "baseline" / "result.json")
    records = [read_json(p) for p in output.rglob("result.json")
               if p.parent.name != "baseline"]
    records.sort(key=lambda r: (r["kind"], r["reference"], r["iteration"], r["method"]))
    columns = [
        "model", "reference", "method", "kind", "iteration", "seed",
        "compression_total_pct", "compression_step_pct", "erank_limit_before_pct",
        "erank_limit_after_pct", "remaining_to_erank_pct", "remaining_channels",
        "stable_layers", "max_layer_gap", "converged",
        "reference_target_parameters", "budget_difference_parameters",
        "accuracy_before_ft", "accuracy_after_ft", "accuracy_scratch",
        "accuracy_delta_baseline", "parameters", "flops", "latency_ms",
        "finetune_epochs", "scratch_epochs", "widths_before", "widths",
    ]
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for method in ("spatial", "pooled"):
            writer.writerow({
                "model": "ViT-Tiny", "reference": method, "method": "original",
                "kind": "baseline", "iteration": 0, "compression_total_pct": 0,
                "erank_limit_after_pct": baseline["rank_limits"][method]["estimated_limit_pct"],
                "accuracy_after_ft": baseline["accuracy"],
                "parameters": baseline["parameters"],
                "flops": baseline["flops"], "latency_ms": baseline["latency_ms"],
            })
        for row in records:
            writer.writerow({key: row.get(key) for key in columns})
    layer_columns = ["reference", "method", "kind", "iteration", "stage",
                     "layer", "channels", "erank_spatial", "erank_pooled"]
    with (output / "layers.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=layer_columns)
        writer.writeheader()
        for rec in records:
            for stage, key in (("before", "ranks_before"),
                               ("after_finetune", "ranks_after_finetune"),
                               ("after_scratch", "ranks_after_scratch")):
                for row in rec.get(key) or []:
                    writer.writerow({
                        "reference": rec["reference"], "method": rec["method"],
                        "kind": rec["kind"], "iteration": rec["iteration"],
                        "stage": stage, **row,
                    })

    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for xfield, xlabel in (("parameters", "Parameters"),
                           ("flops", "FLOPs (approximate)"),
                           ("latency_ms", "Latency, ms (batch=1)")):
        fig, ax = plt.subplots(figsize=(11, 6))
        for ref in ("spatial", "pooled"):
            for method in (ref, "uniform", "random", "l1"):
                group = [r for r in records if r["kind"] == "iterative" and
                         r["reference"] == ref and r["method"] == method]
                group.sort(key=lambda r: r["iteration"])
                if not group:
                    continue
                label = ref if method == ref else f"{method} ({ref} budget)"
                ax.plot([r[xfield] for r in group],
                        [r["accuracy_after_ft"] for r in group],
                        marker="o", label=label)
                scratches = [r for r in group if r["accuracy_scratch"] is not None]
                if scratches:
                    ax.scatter([r[xfield] for r in scratches],
                               [r["accuracy_scratch"] for r in scratches],
                               marker="x", s=65, label=label + " scratch")
        for r in records:
            if r["kind"] == "one_shot":
                ax.scatter(r[xfield], r["accuracy_after_ft"], marker="D", s=60,
                           label=r["reference"] + " one-shot")
        ax.axhline(baseline["accuracy"], linestyle=":", color="gray",
                   label="Uncompressed ViT-Tiny")
        ax.set(xlabel=xlabel, ylabel="Validation accuracy, %")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(plots / f"accuracy_vs_{xfield}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for pos, ref in enumerate(("spatial", "pooled")):
        group = [r for r in records if r["kind"] == "iterative" and
                 r["reference"] == ref and r["method"] == ref]
        group.sort(key=lambda r: r["iteration"])
        if not group:
            continue
        x = [0] + [r["iteration"] for r in group]
        actual = [0] + [r["compression_total_pct"] for r in group]
        estimate = ([baseline["rank_limits"][ref]["estimated_limit_pct"]] +
                    [r["erank_limit_after_pct"] for r in group])
        axes[pos].plot(x, actual, marker="o", label="Actual")
        axes[pos].plot(x, estimate, marker="x", linestyle="--", label="ERank limit")
        axes[pos].set(title=ref.capitalize(), xlabel="Iteration",
                      ylabel="Parameter reduction, %")
        axes[pos].grid(alpha=0.3)
        axes[pos].legend()
    fig.tight_layout()
    fig.savefig(plots / "compression_convergence.png", dpi=160)
    plt.close(fig)

    rank_rows = []
    with (output / "baseline" / "rank_epochs.csv").open(newline="", encoding="utf-8") as file:
        rank_rows = list(csv.DictReader(file))
    for ref in ("spatial", "pooled"):
        fig, ax = plt.subplots(figsize=(12, 6))
        for layer in sorted({r["layer"] for r in rank_rows},
                            key=lambda s: int(s.split(".")[1])):
            group = [r for r in rank_rows if r["layer"] == layer]
            ax.plot([int(r["epoch"]) for r in group],
                    [float(r[f"erank_{ref}"]) for r in group],
                    marker="o", label=layer)
        ax.set(title=f"ViT-Tiny: {ref} Effective Rank during training",
               xlabel="Epoch", ylabel="Effective Rank")
        ax.grid(alpha=0.3)
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(plots / f"rank_epochs_{ref}.png", dpi=160)
        plt.close(fig)
    print(f"Saved {output / 'results.csv'}, layers.csv, and plots/", flush=True)


def main():
    parser = argparse.ArgumentParser(description="ViT-Tiny Effective Rank project experiments")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", type=Path, default=Path("runs/resnet20_15ep/split.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/vit_tiny"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--scratch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--scratch-steps", type=int, nargs="*", default=[5],
                        help="Steps at which to retrain matched models from scratch")
    parser.add_argument("--one-shot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--methods", nargs="+", choices=["spatial", "pooled"],
                        default=["spatial", "pooled"])
    parser.add_argument("--baselines", nargs="*", choices=["uniform", "random", "l1"],
                        default=["uniform", "random", "l1"])
    parser.add_argument("--rank-images", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.finetune_epochs < 1 or args.steps < 1:
        parser.error("Epochs and steps must be positive")
    if args.rank_images < 2 or args.rank_images > 5000:
        parser.error("rank-images must be between 2 and 5000")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    seed_everything(args.seed)

    if args.dry_run:
        full = ViTTiny()
        widths = model_widths(full)
        smaller = compressed_copy(full, [max(1, w // 2) for w in widths])
        with torch.inference_mode():
            assert smaller(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
        print(f"ViT-Tiny, blocks={DEPTH}, FFN widths={widths}, "
              f"parameters={model_parameters(full):,}")
        print(f"Half FFN widths: parameters={model_parameters(smaller):,}")
        print("Dry run passed, no data or GPU required")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Existing ViT experiment has different settings; change --output-dir")
    save_json(config_path, config)

    split = torch.load(args.split, map_location="cpu", weights_only=True)
    if int(split["seed"]) != args.seed or args.rank_images > len(split["val_indices"]):
        raise ValueError("Split/seed mismatch; ViT must reuse the ResNet validation images")
    images, labels = load_train_pickles(args.data_dir)
    _, val_loader = make_loaders(args, split, images, labels, device.type == "cuda")
    rank_loader = DataLoader(
        Subset(val_loader.dataset, range(args.rank_images)),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    baseline = train_baseline(args, images, labels, split, rank_loader, device)
    print(f"Baseline ViT-Tiny: accuracy={baseline['accuracy']:.2f}%, "
          f"parameters={baseline['parameters']:,}", flush=True)

    for reference in args.methods:
        print(f"\n== {reference.upper()} ERank ==", flush=True)
        for step in range(1, args.steps + 1):
            previous, ranks = last_state(args, reference, reference, step)
            old = model_widths(previous)
            if convergence(old, rank_numbers(ranks, reference))["converged"]:
                print(f"Converged before iteration {step}; stopping")
                break
            widths = next_widths(old, rank_numbers(ranks, reference))
            target_parameters = parameters_at_widths(previous, widths)
            run_job(args, reference, reference, step, "iterative", widths,
                    previous, ranks, baseline, images, labels, split, rank_loader,
                    device, target_parameters)

            for method in args.baselines:
                predecessor, predecessor_ranks = last_state(args, reference, method, step)
                chosen = (matched_l1_widths(predecessor, target_parameters)
                          if method == "l1"
                          else matched_uniform_widths(predecessor, target_parameters))
                run_job(args, reference, method, step, "iterative", chosen,
                        predecessor, predecessor_ranks, baseline, images,
                        labels, split, rank_loader, device, target_parameters)
            create_reports(args.output_dir)
        if args.one_shot:
            base = load_model(args.output_dir / "baseline" / "best.pt")
            original_ranks = baseline["ranks"]
            widths = rank_widths(model_widths(base), rank_numbers(original_ranks, reference))
            run_job(args, reference, reference, 1, "one_shot", widths,
                    base, original_ranks, baseline, images, labels, split, rank_loader,
                    device, parameters_at_widths(base, widths))
            create_reports(args.output_dir)
    create_reports(args.output_dir)


if __name__ == "__main__":
    main()
