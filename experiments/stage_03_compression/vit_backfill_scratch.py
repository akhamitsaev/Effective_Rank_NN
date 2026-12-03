"""Backfill missing ViT-Tiny scratch runs for every saved compression iteration.

Run AFTER the original run_vit.py process finishes. This script never
repeats rank-driven pruning or fine-tuning. It trains each distinct saved
FFN architecture from scratch once (same seed/split/schedule), reuses a saved
scratch run for duplicate architectures, and rebuilds results.csv and plots.

Example:
    python vit_backfill_scratch.py --device cuda --dry-run
    python vit_backfill_scratch.py --device cuda
"""

import argparse
import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset

from src.data.cifar10 import load_train_pickles
from experiments.stage_03_compression.run_compression import make_loaders
from experiments.stage_03_compression.run_vit import create_reports, read_json, save_json, train_stage
from experiments.stage_01_baseline.train import seed_everything
from src.models.vit_tiny import ViTTiny


def discover_jobs(output, config, require_complete):
    """Use committed per-step result.json files as the experiment manifest."""
    references = config.get("methods", ["spatial", "pooled"])
    comparisons = config.get("baselines", ["uniform", "random", "l1"])
    steps = int(config.get("steps", 5))
    jobs = []
    missing = []
    for reference in references:
        for step in range(1, steps + 1):
            for method in (reference, *comparisons):
                path = (output / reference / method /
                        f"step_{step}" / "result.json")
                if path.exists():
                    jobs.append((path, read_json(path)))
                else:
                    missing.append(str(path))
        if config.get("one_shot", True):
            path = output / "one_shot" / reference / "result.json"
            if path.exists():
                jobs.append((path, read_json(path)))
            else:
                missing.append(str(path))
    if missing and require_complete:
        raise RuntimeError(
            "Main ViT run has not finished yet. First finish run_vit.py.\n"
            "Missing saved steps:\n" + "\n".join(missing[:12])
        )
    return jobs, missing


def valid_scratch(stage_dir, epochs, expected_widths):
    stage_file = stage_dir / "stage.json"
    best = stage_dir / "best.pt"
    if not stage_file.exists() or not best.exists():
        return None
    data = read_json(stage_file)
    if (data.get("mode") != "scratch"
            or int(data.get("epochs", -1)) != epochs
            or list(data.get("widths", [])) != list(expected_widths)
            or not data.get("ranks")):
        return None
    return data


def write_summary(output, jobs, provenance):
    summary = output / "scratch_backfill.csv"
    fields = [
        "reference", "method", "kind", "iteration", "widths",
        "accuracy_after_ft", "accuracy_scratch", "scratch_shared_with"
    ]
    with summary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for path, _original in jobs:
            record = read_json(path)
            writer.writerow({
                **{name: record.get(name) for name in fields if name != "scratch_shared_with"},
                "scratch_shared_with": provenance.get(str(path),
                                                       record.get("scratch_shared_with", "")),
            })
    print(f"Saved {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Backfill ViT-Tiny scratch training for all saved iterative steps"
    )
    parser.add_argument("--vit-dir", type=Path, default=Path("runs/vit_tiny"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = args.vit_dir
    config_file = output / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"Original ViT config is missing: {config_file}")
    config = read_json(config_file)
    if not config.get("scratch", True):
        raise ValueError("This run was configured with --no-scratch; check original configuration")
    jobs, missing = discover_jobs(output, config, require_complete=not args.dry_run)
    if not jobs:
        raise FileNotFoundError("No completed ViT compression results found")

    epochs = int(config["epochs"])
    done, cache, to_train = [], {}, []
    # The scratch stage depends only on architecture widths, random seed,
    # train/validation split and training hyperparameters, which are identical
    # for all jobs in this ViT experiment.
    for path, rec in jobs:
        widths = tuple(int(w) for w in rec["widths"])
        stage_dir = path.parent / "scratch"
        existing = valid_scratch(stage_dir, epochs, widths)
        if existing:
            cache.setdefault(widths, (stage_dir, existing))
            done.append((path, rec))
        else:
            to_train.append((path, rec))

    unique = set()
    for _path, rec in to_train:
        widths = tuple(int(w) for w in rec["widths"])
        if widths not in cache:
            unique.add(widths)

    print(f"Saved experiments: {len(jobs)}", flush=True)
    print(f"With scratch checkpoint: {len(done)}", flush=True)
    print(f"Without scratch: {len(to_train)}", flush=True)
    print(f"Additional distinct architectures requiring training: {len(unique)}",
          flush=True)
    if missing:
        print(f"Unfinished main-run experiments: {len(missing)}")
    if args.dry_run:
        for widths in sorted(unique):
            print(f"  scratch widths: {list(widths)}")
        print("Dry run: nothing trained or modified")
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    torch.backends.cudnn.benchmark = device.type == "cuda"
    original_args = SimpleNamespace(**config)
    original_args.data_dir = Path(config["data_dir"])
    original_args.output_dir = output
    original_args.split = Path(config["split"])
    seed_everything(int(original_args.seed))
    split = torch.load(original_args.split, map_location="cpu", weights_only=True)
    if int(split["seed"]) != int(original_args.seed):
        raise ValueError("Original validation split seed mismatch")
    if int(original_args.rank_images) > len(split["val_indices"]):
        raise ValueError("rank-images exceeds validation size")
    images, labels = load_train_pickles(original_args.data_dir)
    _, val_loader = make_loaders(
        original_args, split, images, labels, device.type == "cuda"
    )
    rank_loader = DataLoader(
        Subset(val_loader.dataset, range(int(original_args.rank_images))),
        batch_size=int(original_args.batch_size),
        num_workers=int(original_args.workers),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    provenance = {}
    for idx, (path, rec) in enumerate(jobs, 1):
        widths = tuple(int(w) for w in rec["widths"])
        stage_dir = path.parent / "scratch"
        stage = valid_scratch(stage_dir, epochs, widths)
        if stage:
            print(f"[{idx}/{len(jobs)}] existing scratch: {path.parent}", flush=True)
        elif widths in cache:
            source, stage = cache[widths]
            stage_dir.mkdir(parents=True, exist_ok=True)
            for name in ("best.pt", "history.csv", "stage.json"):
                source_file = source / name
                if not source_file.is_file():
                    raise FileNotFoundError(f"Cannot reuse missing file {source_file}")
                shutil.copy2(source_file, stage_dir / name)
            provenance[str(path)] = str(source.relative_to(output))
            print(f"[{idx}/{len(jobs)}] shared scratch: {path.parent} "
                  f"<- {source.relative_to(output)}", flush=True)
        else:
            print(f"[{idx}/{len(jobs)}] TRAIN from scratch: "
                  f"{path.parent} widths={list(widths)}", flush=True)
            # train_stage("scratch") creates a fresh ViTTiny and trains it
            # with the original scratch hyperparameters and same random seed.
            stage = train_stage(
                original_args, ViTTiny(list(widths)), stage_dir, "scratch",
                images, labels, split, rank_loader, device
            )
            cache[widths] = (stage_dir, stage)

        rec["accuracy_scratch"] = stage["accuracy"]
        rec["ranks_after_scratch"] = stage["ranks"]
        rec["scratch_epochs"] = stage["epochs"]
        if str(path) in provenance:
            rec["scratch_shared_with"] = provenance[str(path)]
        save_json(path, rec)
        # Rebuild after every completed job; restart is safe.
        create_reports(output)
        write_summary(output, jobs, provenance)

    print(f"\nAll saved ViT experiments have scratch results: "
          f"{output / 'results.csv'}", flush=True)


if __name__ == "__main__":
    main()
