"""Reproducible ResNet-20 baseline training on CIFAR-10.

Training uses 45k examples; validation uses a disjoint 5k subset of the
official 50k training split. The official test set is never used here.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from src.data.cifar10 import load_train_pickles
from src.models.resnet20 import resnet20


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


class CIFAR10Pickles(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        return self.transform(image), int(self.labels[index])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 ResNet-20 baseline")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/resnet20_seed42"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", type=Path, default=None, help="Resume from last.pt")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive; workers cannot be negative")
    if not 0 < args.val_size < 50000:
        parser.error("val-size must be between 1 and 49999")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loaders(args: argparse.Namespace, use_cuda: bool):
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_tf = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
         transforms.ToTensor(), normalize]
    )
    eval_tf = transforms.Compose([transforms.ToTensor(), normalize])
    images, labels = load_train_pickles(args.data_dir)
    train_full = CIFAR10Pickles(images, labels, train_tf)
    val_full = CIFAR10Pickles(images, labels, eval_tf)
    print(f"Local CIFAR-10: {len(images):,} images, shape {images.shape[1:]}, "
          f"labels {np.unique(labels).tolist()}")

    split_path = args.output_dir / "split.pt"
    if split_path.exists():
        split = torch.load(split_path, map_location="cpu", weights_only=True)
        if split["seed"] != args.seed or split["val_size"] != args.val_size:
            raise ValueError("Existing split.pt has a different seed/val-size; use a new output-dir")
        train_idx, val_idx = split["train_indices"], split["val_indices"]
    else:
        permutation = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(args.seed))
        val_idx = permutation[:args.val_size].tolist()
        train_idx = permutation[args.val_size:].tolist()
        torch.save({"seed": args.seed, "val_size": args.val_size,
                    "train_indices": train_idx, "val_indices": val_idx}, split_path)

    common = {"num_workers": args.workers, "pin_memory": use_cuda,
              "persistent_workers": args.workers > 0}
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=args.batch_size,
                              shuffle=True, generator=generator, **common)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=args.batch_size,
                            shuffle=False, **common)
    return train_loader, val_loader


def one_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total_examples = 0
    start = time.perf_counter()
    with torch.enable_grad() if training else torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += labels.size(0)
    return {"loss": total_loss / total_examples,
            "accuracy": 100.0 * total_correct / total_examples,
            "seconds": time.perf_counter() - start}


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot see a CUDA GPU")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    use_amp = args.amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = device.type == "cuda"
    seed_everything(args.seed)

    train_loader, val_loader = build_loaders(args, use_cuda=device.type == "cuda")
    model = resnet20().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    start_epoch, best_accuracy = 1, -1.0

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_accuracy = checkpoint["best_val_accuracy"]
        if checkpoint["config"]["epochs"] != args.epochs:
            raise ValueError("Resume requires the same --epochs as the original run")
    elif (args.output_dir / "last.pt").exists():
        raise FileExistsError("Output directory contains last.pt; use --resume or a new directory")

    config = {**vars(args), "data_dir": str(args.data_dir), "output_dir": str(args.output_dir),
              "resume": str(args.resume) if args.resume else None,
              "torch_version": str(torch.__version__), "device_used": str(device),
              "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "train_examples": len(train_loader.dataset), "val_examples": len(val_loader.dataset)}
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    history_path = args.output_dir / "history.csv"
    if start_epoch > 1 and not history_path.exists():
        raise FileNotFoundError("Cannot resume: history.csv is missing")
    fieldnames = ["epoch", "lr", "train_loss", "train_accuracy", "val_loss",
                  "val_accuracy", "train_seconds", "val_seconds"]
    with history_path.open("a" if start_epoch > 1 else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if start_epoch == 1:
            writer.writeheader()
        print(f"Device: {device} | parameters: {sum(p.numel() for p in model.parameters()):,}")
        for epoch in range(start_epoch, args.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train = one_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
            val = one_epoch(model, val_loader, criterion, device, use_amp=use_amp)
            scheduler.step()
            writer.writerow({"epoch": epoch, "lr": lr, "train_loss": train["loss"],
                             "train_accuracy": train["accuracy"], "val_loss": val["loss"],
                             "val_accuracy": val["accuracy"], "train_seconds": train["seconds"],
                             "val_seconds": val["seconds"]})
            file.flush()
            improved = val["accuracy"] > best_accuracy
            if improved:
                best_accuracy = val["accuracy"]
            state = {"epoch": epoch, "model_state_dict": model.state_dict(),
                     "optimizer_state_dict": optimizer.state_dict(),
                     "scheduler_state_dict": scheduler.state_dict(),
                     "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                     "best_val_accuracy": best_accuracy, "config": config}
            torch.save(state, args.output_dir / "last.pt")
            if improved:
                torch.save(state, args.output_dir / "best.pt")
            print(f"{epoch:03d}/{args.epochs} | train={train['accuracy']:.2f}% "
                  f"val={val['accuracy']:.2f}% | best={best_accuracy:.2f}% "
                  f"| {train['seconds'] + val['seconds']:.1f}s", flush=True)

    print(f"Done. Best validation accuracy: {best_accuracy:.2f}%")
    print(f"Saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    # Required for DataLoader multiprocessing on Windows.
    main()
