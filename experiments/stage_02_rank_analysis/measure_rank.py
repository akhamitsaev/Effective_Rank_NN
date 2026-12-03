"""Measure effective rank of ResNet-20 activations on CIFAR-10 validation data.

Two representations are compared:
1. Pooled: one channel vector per image (global average pooling).
2. Spatial: one channel vector per spatial position of each image.

The effective rank is exp(-sum(p * log(p))), where p contains normalized
singular values of the centered activation matrix (Roy & Vetterli, 2007).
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
from torchvision import transforms

from src.data.cifar10 import load_train_pickles
from src.models.resnet20 import resnet20
from experiments.stage_01_baseline.train import CIFAR10Pickles, CIFAR_MEAN, CIFAR_STD


class ActivationStatistics:
    """Accumulate X.T @ X and column sums without storing all activations."""

    def __init__(self, channels: int, device: torch.device):
        self.values = {}
        for name in ("pooled", "spatial"):
            self.values[name] = {
                "count": 0,
                "sum": torch.zeros(channels, device=device, dtype=torch.float64),
                "gram": torch.zeros(channels, channels, device=device, dtype=torch.float64),
            }

    def update(self, activation: torch.Tensor) -> None:
        activation = activation.detach().float()
        channels = activation.shape[1]

        pooled = activation.mean(dim=(2, 3))
        spatial = activation.permute(0, 2, 3, 1).reshape(-1, channels)

        for name, x in (("pooled", pooled), ("spatial", spatial)):
            state = self.values[name]
            state["count"] += x.shape[0]
            state["sum"] += x.sum(dim=0, dtype=torch.float64)
            state["gram"] += (x.T @ x).double()

    def effective_rank(self, name: str) -> float:
        state = self.values[name]
        n = state["count"]
        if n < 2:
            raise ValueError("At least two observations are needed")

        # X is centered over all observations. The eigenvalues of X.T @ X
        # equal the squared singular values of X.
        gram = state["gram"] - torch.outer(state["sum"], state["sum"]) / n
        gram = (gram + gram.T) / 2
        singular_values = torch.linalg.eigvalsh(gram.cpu()).clamp_min(0).sqrt()

        total = singular_values.sum()
        if total <= 0:
            return 0.0
        probabilities = singular_values / total
        probabilities = probabilities[probabilities > 0]
        entropy = -(probabilities * probabilities.log()).sum()
        return entropy.exp().item()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure ResNet-20 activation effective rank")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=None,
                        help="Validation split.pt (default: next to checkpoint)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/rank"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=None,
                        help="Use the first N validation images (default: all 5000)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers cannot be negative")
    if args.max_images is not None and args.max_images < 2:
        parser.error("max-images must be at least 2")
    return args


def make_plot(rows: list[dict], path: Path) -> None:
    names = [row["layer"] for row in rows]
    positions = list(range(len(names)))
    widths = [row["channels"] for row in rows]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for mode, label in (("pooled", "Global average pooling"),
                        ("spatial", "Spatial positions")):
        axes[0].plot(positions, [row[f"erank_{mode}"] for row in rows],
                     marker="o", label=label)
        axes[1].plot(positions, [row[f"ratio_{mode}"] for row in rows],
                     marker="o", label=label)

    axes[0].plot(positions, widths, "k--", alpha=0.5, label="Number of channels")
    axes[0].set_ylabel("Effective rank")
    axes[1].set_ylabel("Effective rank / channels")
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    axes[1].set_xticks(positions, names, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def measure_model_ranks(model, loader, device: torch.device):
    """Measure validation accuracy and both effective ranks for a model in memory."""
    names = [f"layer{stage}.{block}.conv1"
             for stage in (1, 2, 3) for block in range(3)]
    stats = {}
    hooks = []
    model.eval()
    for name in names:
        module = model.get_submodule(name)
        if not isinstance(module, nn.Conv2d):
            raise TypeError(f"Expected a convolution: {name}")
        stats[name] = ActivationStatistics(module.out_channels, device)

        def save_activation(_module, _inputs, output, layer=name):
            stats[layer].update(output)

        hooks.append(module.register_forward_hook(save_activation))

    correct = total = 0
    try:
        with torch.inference_mode():
            for batch, targets in loader:
                batch = batch.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                predictions = model(batch).argmax(dim=1)
                correct += (predictions == targets).sum().item()
                total += targets.size(0)
    finally:
        for hook in hooks:
            hook.remove()

    rows = []
    for name in names:
        channels = model.get_submodule(name).out_channels
        pooled = stats[name].effective_rank("pooled")
        spatial = stats[name].effective_rank("spatial")
        rows.append({
            "layer": name,
            "channels": channels,
            "erank_pooled": round(pooled, 4),
            "erank_spatial": round(spatial, 4),
            "ratio_pooled": round(pooled / channels, 4),
            "ratio_spatial": round(spatial / channels, 4),
        })
    return rows, 100 * correct / total


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = resnet20(hidden_channels=checkpoint.get("hidden_channels")).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Reuse the exact validation split from baseline training.
    split_path = args.split or (args.checkpoint.parent / "split.pt")
    if not split_path.exists():
        raise FileNotFoundError(f"Training split not found: {split_path}")
    split = torch.load(split_path, map_location="cpu", weights_only=True)
    indices = split["val_indices"]
    if args.max_images is not None:
        indices = indices[:args.max_images]

    images, labels = load_train_pickles(args.data_dir)
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    ])
    dataset = Subset(CIFAR10Pickles(images, labels, transform), indices)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")

    rows, accuracy = measure_model_ranks(model, loader, device)
    print(f"Validation: {len(dataset)} images | accuracy: {accuracy:.2f}%")
    print(f"Checkpoint epoch: {checkpoint['epoch']} | device: {device}")
    for row in rows:
        name = row["layer"]
        channels = row["channels"]
        pooled = row["erank_pooled"]
        spatial = row["erank_spatial"]
        print(f"{name:22s} channels={channels:2d} "
              f"pooled={pooled:6.2f} spatial={spatial:6.2f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ranks.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_path = args.output_dir / "ranks.png"
    make_plot(rows, plot_path)
    print(f"Saved: {csv_path}, {plot_path}")


if __name__ == "__main__":
    # Required for DataLoader workers on Windows.
    main()
