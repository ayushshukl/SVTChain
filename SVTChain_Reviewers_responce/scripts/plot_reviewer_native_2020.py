#!/usr/bin/env python3
"""Render the archived October 2020 daily replay with publication-readable dates.

This presentation-only script uses the verified daily CSV without recomputing,
editing or replacing any experiment output. It writes only to supplement/figures.
"""
from pathlib import Path
import csv
from datetime import date
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results_targeted/native_2020/daily_local.csv"
OUT = ROOT / "supplement/figures"
CASES = {"C4": "C4", "C10": "C10"}

def main():
    with SOURCE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        key = r["case"].split("_")[0]
        groups.setdefault(key, []).append(
            (date.fromisoformat(r["day"]), float(r["grid_import_kwh"]),
             float(r["delivered_p2p_kwh"]))
        )
    assert set(groups) == set(CASES) and len(rows) == 62
    for key in CASES:
        groups[key].sort()
        assert [x[0] for x in groups[key]] == [date(2020, 10, day) for day in range(1, 32)]
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 10, "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.55), sharex=True,
                             layout="constrained")
    for key, colour, marker, linestyle in [
        ("C10", "#0072B2", "o", "-"), ("C4", "#D55E00", "s", "--")
    ]:
        data = groups[key]
        dates = [r[0] for r in data]
        for index, ax in enumerate(axes, 1):
            ax.plot(dates, [r[index] for r in data],
                    color=colour, marker=marker, markersize=3.4,
                    linestyle=linestyle, linewidth=1.35, label=key)
    axes[0].set_ylabel("Grid import (kWh/day)")
    axes[1].set_ylabel("Delivered P2P (kWh/day)")
    axes[1].set_xlabel("Pacific calendar date (2020)")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    axes[1].set_xticks([date(2020, 10, day) for day in (1, 8, 15, 22, 29)])
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].set_xlim(date(2020, 9, 30), date(2020, 11, 1))
    for ax in axes:
        ax.grid(alpha=0.22)
    fig.suptitle("October 2020: ACN and NSRDB at native half-hour intervals",
                 fontsize=11)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "Figure_R06_October2020_Publication"
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": "October 2020 native-time replay"})
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("Source:", SOURCE.relative_to(ROOT))
    print("Source SHA-256:", hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    print("Rendered both cases using all 62 saved daily rows; numerical evidence unchanged.")

if __name__ == "__main__":
    main()
