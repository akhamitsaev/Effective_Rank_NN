"""Measure ResNet-20 activation ERank at fixed epochs during genuine training.

This is a new 50-epoch training run; the old best.pt cannot reconstruct ranks
at earlier epochs. Uses the original 45k/5k split and original SGD schedule.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.cifar10 import load_train_pickles
from experiments.stage_02_rank_analysis.measure_rank import measure_model_ranks
from src.models.resnet20 import resnet20
from experiments.stage_03_compression.run_compression import make_loaders
from experiments.stage_01_baseline.train import one_epoch, seed_everything


def plot_results(records, output):
    for method in ("spatial", "pooled"):
        fig, ax = plt.subplots(figsize=(11, 6))
        for layer in sorted({r["layer"] for r in records}):
            values = [r for r in records if r["layer"] == layer]
            ax.plot([int(r["epoch"]) for r in values],
                    [float(r[f"erank_{method}"]) for r in values],
                    marker="o", label=layer)
        ax.set(xlabel="Training epoch", ylabel=f"{method.capitalize()} Effective Rank",
               title="ResNet-20: rank dynamics during training")
        ax.legend(ncol=3, fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / f"rank_epochs_{method}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="ERank change across training epochs")
    parser.add_argument("--split", type=Path, default=Path("runs/resnet20_15ep/split.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/rank_dynamics"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--measure-epochs", type=int, nargs="+", default=[0, 1, 5, 10, 20, 30, 40, 50])
    parser.add_argument("--rank-images", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if any(v < 0 or v > args.epochs for v in args.measure_epochs) or args.epochs < 1:
        parser.error("Measure epochs must be in [0, epochs]")
    if not 2 <= args.rank_images <= 5000 or args.workers < 0 or args.batch_size < 1:
        parser.error("Invalid rank-images, batch-size or workers")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "rank_epochs.csv").exists() or (output / "training_history.csv").exists():
        raise FileExistsError("Output already contains results; choose another --output-dir")
    seed_everything(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    split = torch.load(args.split, map_location="cpu", weights_only=True)
    if int(split["seed"]) != args.seed or args.rank_images > len(split["val_indices"]):
        raise ValueError("Split seed mismatch or rank-images exceeds validation size")
    images, labels = load_train_pickles(args.data_dir)
    train_loader, val_loader = make_loaders(args, split, images, labels, device.type == "cuda")
    rank_loader = DataLoader(
        Subset(val_loader.dataset, range(args.rank_images)),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = resnet20().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda") if device.type == "cuda" else None
    rank_fields = ["epoch", "validation_accuracy", "layer", "channels",
                   "erank_spatial", "erank_pooled", "ratio_spatial", "ratio_pooled"]
    history_fields = ["epoch", "train_accuracy", "val_accuracy"]
    with (output / "rank_epochs.csv").open("w", newline="", encoding="utf-8") as rank_file, \
         (output / "training_history.csv").open("w", newline="", encoding="utf-8") as history_file:
        rank_writer = csv.DictWriter(rank_file, fieldnames=rank_fields)
        history_writer = csv.DictWriter(history_file, fieldnames=history_fields)
        rank_writer.writeheader()
        history_writer.writeheader()

        def record(epoch):
            rows, accuracy = measure_model_ranks(model, rank_loader, device)
            for row in rows:
                rank_writer.writerow({"epoch": epoch, "validation_accuracy": round(accuracy, 4), **row})
            rank_file.flush()
            print(f"  ERank at epoch {epoch}: validation={accuracy:.2f}%", flush=True)

        requested = set(args.measure_epochs)
        if 0 in requested:
            record(0)
        for epoch in range(1, args.epochs + 1):
            tr = one_epoch(model, train_loader, criterion, device, optimizer,
                           scaler, use_amp=device.type == "cuda")
            val = one_epoch(model, val_loader, criterion, device,
                            use_amp=device.type == "cuda")
            scheduler.step()
            history_writer.writerow({"epoch": epoch, "train_accuracy": tr["accuracy"],
                                     "val_accuracy": val["accuracy"]})
            history_file.flush()
            if epoch in requested:
                record(epoch)
            if epoch % 5 == 0 or epoch == 1:
                print(f"Epoch {epoch}/{args.epochs}: val={val['accuracy']:.2f}%", flush=True)
    with (output / "rank_epochs.csv").open(newline="", encoding="utf-8") as file:
        plot_results(list(csv.DictReader(file)), output)
    print(f"Saved: {output / 'rank_epochs.csv'}")


if __name__ == "__main__":
    main()
