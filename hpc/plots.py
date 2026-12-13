"""Generate publication-size figures from one host's verified results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


COLORS = ("#005A8D", "#BA4800", "#00734F", "#8E4585")
MARKERS = ("o", "s", "^", "D")
LINES = ("-", "--", "-.", ":")


def finish(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def count_axis(ax, ticks):
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.grid(which="major", alpha=.22)


def draw_series(ax, x, y, index, name):
    ax.plot(x, y, color=COLORS[index], linestyle=LINES[index], marker=MARKERS[index],
            markerfacecolor="white", markeredgewidth=1.4, markersize=6,
            linewidth=1.8, label=name)


def batch_figure(root, summary, host):
    series = []
    for backend in ("seq", "omp", "mpi", "cuda"):
        rows = [r for r in summary if r["backend"] == backend]
        if backend == "omp":
            rows = [r for r in rows if r["schedule"] == "static" and r["chunk"] == 0]
        if backend in ("omp", "mpi") and rows:
            workers = max(r["workers"] for r in rows if r["workers"] <= 4)
            rows = [r for r in rows if r["workers"] == workers]
            group = "thread" if backend == "omp" else "rank"
            name = f"{'OpenMP' if backend == 'omp' else 'MPI'} · {workers} {group}{'s' if workers != 1 else ''}"
        elif backend == "cuda":
            rows = [r for r in rows if r["block"] == 256]
            name = "CUDA · 256 threads/block"
        else:
            name = "Sequential CPU"
        if rows:
            series.append((name, sorted(rows, key=lambda r: r["batch"])))

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), layout="constrained")
    metrics = (("records_per_s", "Throughput", "Records per second"),
               ("median_ms", "Median batch latency", "Milliseconds"),
               ("p95_ms", "95th-percentile batch latency", "Milliseconds"))
    batches = sorted({r["batch"] for _, rows in series for r in rows})
    for ax, (metric, title, unit) in zip(axes, metrics):
        for index, (name, rows) in enumerate(series):
            draw_series(ax, [r["batch"] for r in rows], [r[metric] for r in rows], index, name)
        ax.set(xscale="log", yscale="log", xlabel="Records per batch", ylabel=unit, title=title)
        count_axis(ax, batches)
    fig.suptitle(f"Inference performance by batch size  |  {host}")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=min(len(series), 4), frameon=False)
    finish(fig, root / "throughput_latency.png")


def scaling_figure(root, summary, host):
    groups = {}
    for backend in ("omp", "mpi"):
        rows = [r for r in summary if r["backend"] == backend]
        if backend == "omp":
            rows = [r for r in rows if r["schedule"] == "static" and r["chunk"] == 0]
        if rows:
            groups[backend] = rows
    if not groups:
        return
    batches = sorted({r["batch"] for rows in groups.values() for r in rows})
    fig, axes = plt.subplots(2, len(groups), squeeze=False, sharex="col", sharey="row",
                             figsize=(5.4 * len(groups), 7.5), layout="constrained")
    for col, (backend, rows) in enumerate(groups.items()):
        workers = sorted({r["workers"] for r in rows})
        family = "OpenMP" if backend == "omp" else "MPI"
        for j, (metric, title, unit) in enumerate((("speedup", "Speedup", "Sequential / parallel median"),
                                                    ("efficiency_pct", "Efficiency", "Speedup / workers (%)"))):
            ax = axes[j, col]
            for index, batch in enumerate(batches):
                points = sorted((r for r in rows if r["batch"] == batch), key=lambda r: r["workers"])
                draw_series(ax, [p["workers"] for p in points], [p[metric] for p in points], index,
                            f"{batch:,} record{'s' if batch != 1 else ''}")
            ax.set_xscale("log", base=2)
            count_axis(ax, workers)
            ax.set_title(f"{family} {title.lower()}")
            ax.set_ylim(bottom=0)
            if col == 0:
                ax.set_ylabel(unit)
            if j == 1:
                ax.set_xlabel("OpenMP threads" if backend == "omp" else "MPI ranks")
    fig.suptitle(f"CPU scaling against sequential inference  |  {host}")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=min(len(batches), 4), frameon=False)
    finish(fig, root / "cpu_scaling.png")


def confusion_figure(root, quality, host):
    counts = np.array([[quality["tn"], quality["fp"]], [quality["fn"], quality["tp"]]], dtype=int)
    totals = counts.sum(axis=1, keepdims=True)
    proportions = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    fig, ax = plt.subplots(figsize=(5.4, 4.8), layout="constrained")
    ax.imshow(proportions, vmin=0, vmax=1, cmap="Blues")
    for row, col in np.ndindex(2, 2):
        frac = proportions[row, col]
        rate = f"{frac:.1%}" if totals[row, 0] else "no records"
        ax.text(col, row, f"{counts[row, col]:,}\n({rate})", ha="center", va="center",
                color="white" if frac > .57 else "#142C42", fontsize=14)
    names = ["Normal (0)", "Attack (1)"]
    ax.set_xticks([0, 1], labels=names)
    ax.set_yticks([0, 1], labels=names)
    ax.set(xlabel="Predicted label", ylabel="Actual label",
           title=f"Held-out classification  |  {host}\n{counts.sum():,} records · percentages by true class")
    finish(fig, root / "confusion.png")


def make_plots(root, summary, quality, host):
    figures = Path(root) / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.titlesize": 15}):
        batch_figure(figures, summary, host)
        scaling_figure(figures, summary, host)
        confusion_figure(figures, quality, host)
