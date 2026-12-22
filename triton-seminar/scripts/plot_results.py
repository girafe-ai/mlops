#!/usr/bin/env python3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SUMMARY_CSV = Path("results/load_test_summary.csv")
PLOTS_DIR = Path("results/plots")
TABLE_MD = Path("results/summary_table.md")


PLOTS = [
    ("throughput_rps", "Throughput, requests/s", "throughput_vs_concurrency.png"),
    ("throughput_samples_s", "Throughput, images/s", "samples_vs_concurrency.png"),
    ("avg_latency_ms", "Average latency, ms", "avg_latency_vs_concurrency.png"),
    ("p95_latency_ms", "P95 latency, ms", "p95_latency_vs_concurrency.png"),
    ("p99_latency_ms", "P99 latency, ms", "p99_latency_vs_concurrency.png"),
]


def plot_metric(df: pd.DataFrame, metric: str, ylabel: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    for (model_name, batch_size), group in df.groupby(["model_name", "batch_size"]):
        group = group.sort_values("concurrency")
        ax.plot(
            group["concurrency"],
            group[metric],
            marker="o",
            label=f"{model_name}, batch={batch_size}",
        )
    ax.set_xlabel("Concurrency")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_by_batch_size(df: pd.DataFrame, metric: str, ylabel: str) -> plt.Figure:
    models = sorted(df["model_name"].unique())
    concurrency_levels = sorted(df["concurrency"].unique())
    batch_sizes = sorted(df["batch_size"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5.5 * len(models), 4), sharey=True, squeeze=False
    )
    for ax, model in zip(axes[0], models):
        model_rows = df[df["model_name"] == model]
        for concurrency, group in model_rows.groupby("concurrency"):
            group = group.sort_values("batch_size")
            ax.plot(
                group["batch_size"],
                group[metric],
                color=f"C{concurrency_levels.index(concurrency) % 10}",
                marker="o",
                label=f"Concurrency {concurrency}",
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(batch_sizes, labels=batch_sizes)
        ax.set(xlabel="Client batch size", title=model)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0, 0].set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def main() -> None:
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"{SUMMARY_CSV} does not exist; run load tests first")

    df = pd.read_csv(SUMMARY_CSV)
    if df.empty:
        raise ValueError(f"{SUMMARY_CSV} has no rows; run load tests first")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for metric, ylabel, filename in PLOTS:
        fig = plot_metric(df, metric, ylabel)
        fig.savefig(PLOTS_DIR / filename, dpi=150)
        plt.close(fig)

    table_columns = [
        "model_name",
        "concurrency",
        "batch_size",
        "successful_requests",
        "failed_requests",
        "throughput_rps",
        "throughput_samples_s",
        "avg_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
    ]
    TABLE_MD.write_text(df[table_columns].to_markdown(index=False) + "\n")


if __name__ == "__main__":
    main()
