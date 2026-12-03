"""Compare ResNet-20 compression methods at matched parameter budgets."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.methods.compression import (FULL_WIDTHS, build_compressed_model, choose_widths,
                         load_ranks, parameter_count)
from src.data.cifar10 import load_train_pickles
from src.models.resnet20 import resnet20
from experiments.stage_01_baseline.train import CIFAR10Pickles, CIFAR_MEAN, CIFAR_STD, one_epoch, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Compare compressed ResNet-20 models")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ranks", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/compression"))
    parser.add_argument("--budgets", type=int, nargs="+", default=[18, 30, 45])
    parser.add_argument("--methods", nargs="+", default=["spatial", "pooled", "uniform", "random"],
                        choices=["spatial", "pooled", "uniform", "random"])
    parser.add_argument("--modes", nargs="+", default=["finetune", "scratch"],
                        choices=["finetune", "scratch"])
    parser.add_argument("--epochs", type=int, default=50, help="Training from scratch")
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Show architectures only")
    args = parser.parse_args()
    if not all(0 < p < 100 for p in args.budgets):
        parser.error("budgets must be percentages between 1 and 99")
    if args.epochs < 1 or args.finetune_epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive; workers cannot be negative")
    return args


def make_loaders(args, split, images, labels, use_cuda):
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    val_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_data = Subset(CIFAR10Pickles(images, labels, train_transform), split["train_indices"])
    val_data = Subset(CIFAR10Pickles(images, labels, val_transform), split["val_indices"])
    kwargs = {"batch_size": args.batch_size, "num_workers": args.workers,
              "pin_memory": use_cuda, "persistent_workers": args.workers > 0}
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **kwargs)
    val_loader = DataLoader(val_data, shuffle=False, **kwargs)
    return train_loader, val_loader


def count_flops(model, device):
    """Approximate FLOPs: convolution and linear multiply-adds count as two."""
    operations = 0
    hooks = []

    def hook(module, inputs, output):
        nonlocal operations
        if isinstance(module, nn.Conv2d):
            kernel = module.kernel_size[0] * module.kernel_size[1]
            operations += 2 * output.numel() * (module.in_channels // module.groups) * kernel
        elif isinstance(module, nn.Linear):
            operations += 2 * output.numel() * module.in_features

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(hook))
    model.eval()
    with torch.inference_mode():
        model(torch.zeros(1, 3, 32, 32, device=device))
    for item in hooks:
        item.remove()
    return operations


def inference_time_ms(model, device):
    """Median latency for one image, with CUDA synchronization."""
    model.eval()
    image = torch.randn(1, 3, 32, 32, device=device)
    times = []
    with torch.inference_mode():
        for _ in range(15):
            model(image)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(100):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(image)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def save_checkpoint(path, model, widths, accuracy, epoch):
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                "hidden_channels": widths, "best_val_accuracy": accuracy}, path)


def train_model(args, model, widths, mode, run_dir, device, images, labels, split):
    run_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(args, split, images, labels, device.type == "cuda")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    before = one_epoch(model, val_loader, criterion, device, use_amp=use_amp)["accuracy"]

    epochs = args.finetune_epochs if mode == "finetune" else args.epochs
    learning_rate = 0.01 if mode == "finetune" else 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best = before if mode == "finetune" else -1.0
    if mode == "finetune":
        save_checkpoint(run_dir / "best.pt", model, widths, best, epoch=0)

    seconds = 0.0
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_accuracy", "val_accuracy",
                                                       "train_loss", "val_loss", "seconds"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            train = one_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
            val = one_epoch(model, val_loader, criterion, device, use_amp=use_amp)
            scheduler.step()
            elapsed = train["seconds"] + val["seconds"]
            seconds += elapsed
            writer.writerow({"epoch": epoch, "train_accuracy": train["accuracy"],
                             "val_accuracy": val["accuracy"], "train_loss": train["loss"],
                             "val_loss": val["loss"], "seconds": elapsed})
            file.flush()
            if val["accuracy"] > best:
                best = val["accuracy"]
                save_checkpoint(run_dir / "best.pt", model, widths, best, epoch)
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(f"  {mode} {epoch:03d}/{epochs}: val={val['accuracy']:.2f}% "
                      f"best={best:.2f}%")

    # Measure inference using the best saved weights.
    best_checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    latency = inference_time_ms(model, device)
    result = {"mode": mode, "before_accuracy": round(before, 4),
              "accuracy": round(best, 4), "parameters": sum(p.numel() for p in model.parameters()),
              "flops": count_flops(model, device), "latency_ms": round(latency, 4),
              "train_seconds": round(seconds, 2), "seed": args.seed,
              "epochs": epochs, "widths": widths}
    del train_loader, val_loader
    return result


def write_summary(output_dir, baseline_accuracy):
    results = []
    for filename in output_dir.glob("*/result.json"):
        results.append(json.loads(filename.read_text(encoding="utf-8")))
    if not results:
        return
    results.sort(key=lambda row: (row["mode"], row["method"], row["budget"]))
    csv_path = output_dir / "summary.csv"
    columns = ["method", "budget", "mode", "accuracy", "before_accuracy",
               "parameters", "flops", "latency_ms", "train_seconds", "seed", "epochs"]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, x_field, label in ((axes[0], "parameters", "Parameters"),
                                 (axes[1], "flops", "FLOPs")):
        for mode in ("finetune", "scratch"):
            for method in ("spatial", "pooled", "uniform", "random"):
                values = sorted((r for r in results if r["mode"] == mode and
                                 r["method"] == method), key=lambda r: r[x_field])
                if values:
                    axis.plot([r[x_field] for r in values], [r["accuracy"] for r in values],
                              marker="o", label=f"{method} ({mode})")
        axis.axhline(baseline_accuracy, linestyle="--", color="gray", label="Baseline")
        axis.set_xlabel(label)
        axis.set_ylabel("Validation accuracy, %")
        axis.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_vs_size.png", dpi=160)
    plt.close(fig)
    print(f"Saved {csv_path} and accuracy_vs_size.png")


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.backends.cudnn.benchmark = device.type == "cuda"

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    base_model = resnet20()
    base_model.load_state_dict(checkpoint["model_state_dict"])
    ranks = load_ranks(args.ranks)
    original_parameters = parameter_count(base_model, FULL_WIDTHS)
    print(f"Baseline: {original_parameters:,} parameters, "
          f"validation={checkpoint['best_val_accuracy']:.2f}%")

    jobs = []
    for budget in args.budgets:
        for method in args.methods:
            widths = choose_widths(base_model, ranks, method, budget)
            params = parameter_count(base_model, widths)
            actual_reduction = 100 * (1 - params / original_parameters)
            print(f"{method:8s} target={budget:2d}% actual={actual_reduction:5.2f}% "
                  f"parameters={params:,} widths={widths}")
            jobs.append((budget, method, widths))
    if args.dry_run:
        # Check all tensor shapes and weight transfers before starting training.
        for budget, method, widths in jobs:
            model = build_compressed_model(base_model, widths, method, args.seed)
            model.eval()
            with torch.inference_mode():
                output = model(torch.zeros(2, 3, 32, 32))
            if output.shape != (2, 10):
                raise RuntimeError(f"Unexpected output shape: {output.shape}")
        print("Dry run passed: all compressed models work")
        return

    split_path = args.checkpoint.parent / "split.pt"
    split = torch.load(split_path, map_location="cpu", weights_only=True)
    if split["seed"] != args.seed:
        raise ValueError("Use the same --seed as the baseline split")
    images, labels = load_train_pickles(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for budget, method, widths in jobs:
        for mode in args.modes:
            run_dir = args.output_dir / f"{method}_p{budget}_{mode}_s{args.seed}"
            result_path = run_dir / "result.json"
            if result_path.exists():
                print(f"Skipping completed experiment: {run_dir.name}")
                continue

            seed_everything(args.seed)
            if mode == "finetune":
                model = build_compressed_model(base_model, widths, method, args.seed)
            else:
                model = resnet20(hidden_channels=widths)

            print(f"Starting {run_dir.name}")
            result = train_model(args, model, widths, mode, run_dir, device, images, labels, split)
            result.update({"method": method, "budget": budget})
            result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"Completed {run_dir.name}: {result['accuracy']:.2f}%")
            del model
            write_summary(args.output_dir, checkpoint["best_val_accuracy"])


if __name__ == "__main__":
    # Required for DataLoader multiprocessing on Windows.
    main()
