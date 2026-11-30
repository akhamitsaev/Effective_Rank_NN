"""Plot the results of iterative ResNet-20 compression experiments."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_accuracy(rows, baseline, x_field, x_label, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    groups = defaultdict(list)
    for row in rows:
        if row["kind"] == "iterative":
            groups[(row["reference"], row["method"])].append(row)

    for (reference, method), points in sorted(groups.items()):
        points.sort(key=lambda row: int(row["iteration"]))
        x_values = [float(row[x_field]) for row in points]
        label = method if method == reference else f"{method} ({reference} budget)"
        ax.plot(x_values, [float(row["accuracy_after_ft"]) for row in points],
                marker="o", label=label)
        if all(row["accuracy_scratch"] not in ("", None) for row in points):
            ax.plot(x_values, [float(row["accuracy_scratch"]) for row in points],
                    linestyle="--", alpha=0.6, label=f"{label} (scratch)")

    for row in rows:
        if row["kind"] == "one_shot":
            ax.scatter(float(row[x_field]), float(row["accuracy_after_ft"]),
                       s=85, marker="x", label=f"{row['reference']} one-shot")
    ax.axhline(float(baseline["accuracy"]), color="black", linestyle=":",
               label="Original ResNet-20")
    ax.set(xlabel=x_label, ylabel="Validation accuracy, %")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_rank_compression(rows, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for reference in ("spatial", "pooled"):
        points = sorted((row for row in rows
                         if row["kind"] == "iterative" and row["method"] == reference),
                        key=lambda row: int(row["iteration"]))
        if not points:
            continue
        steps = [int(row["iteration"]) for row in points]
        axes[0].plot(steps, [float(row["compression_total_pct"]) for row in points],
                     marker="o", label=f"{reference}: actual")
        axes[0].plot(steps, [float(row["erank_limit_after_pct"]) for row in points],
                     marker="x", linestyle="--", label=f"{reference}: ERank limit")
        axes[1].plot(steps, [float(row["remaining_channels"]) for row in points],
                     marker="o", label=reference)
    axes[0].set(xlabel="Iteration", ylabel="Reduction from original parameters, %")
    axes[1].set(xlabel="Iteration", ylabel="Channels remaining above rounded ERank")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_layer_rank(rows, output_dir):
    for reference in ("spatial", "pooled"):
        records = [row for row in rows if row["kind"] == "iterative" and
                   row["method"] == reference and row["stage"] == "after_finetune"]
        if not records:
            continue
        fig, ax = plt.subplots(figsize=(11, 6))
        layer_names = sorted({row["layer"] for row in records})
        for name in layer_names:
            values = sorted((row for row in records if row["layer"] == name),
                            key=lambda row: int(row["iteration"]))
            ax.plot([int(row["iteration"]) for row in values],
                    [float(row[f"erank_{reference}"]) for row in values],
                    marker="o", label=name)
        ax.set(xlabel="Compression iteration", ylabel=f"{reference} effective rank")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(output_dir / f"rank_by_layer_{reference}.png", dpi=160)
        plt.close(fig)


def plot_results(output_dir, baseline=None):
    output_dir = Path(output_dir)
    rows = read_csv(output_dir / "results.csv")
    if not rows:
        return
    if baseline is None:
        import json
        baseline = json.loads((output_dir / "baseline.json").read_text(encoding="utf-8"))
    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for x_field, label, filename in (
        ("parameters", "Parameters", "accuracy_vs_parameters.png"),
        ("flops", "FLOPs (multiply-add = 2)", "accuracy_vs_flops.png"),
        ("latency_ms", "Inference latency, ms (batch = 1)", "accuracy_vs_latency.png"),
    ):
        plot_accuracy(rows, baseline, x_field, label, plots / filename)
    plot_rank_compression(rows, plots / "compression_convergence.png")
    plot_layer_rank(read_csv(output_dir / "layers.csv"), plots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw iterative compression figures")
    parser.add_argument("--input-dir", type=Path, default=Path("runs/iterative"))
    arguments = parser.parse_args()
    plot_results(arguments.input_dir)
