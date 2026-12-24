from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def line_plot(frame: pd.DataFrame, x: str, ys: list[str], title: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for column in ys:
        ax.plot(pd.to_datetime(frame[x]), frame[column], label=column.replace("_", " "))
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def bar_plot(frame: pd.DataFrame, category: str, values: list[str], title: str, ylabel: str, path: Path) -> None:
    ax = frame.set_index(category)[values].plot(kind="bar", figsize=(10, 5))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(path, dpi=220)
    plt.close(ax.figure)

