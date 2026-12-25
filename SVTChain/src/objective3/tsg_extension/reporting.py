from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common import extension_root, write_json
from .gates import evaluate_extension_gates


def _read(path:Path)->pd.DataFrame:
    return pd.read_csv(path,low_memory=False) if path.is_file() else pd.DataFrame()


def plot_ieee33_summary(ieee: pd.DataFrame, path: Path, vmin: float = 0.95) -> None:
    """Mark unsolved feeder states separately from solved operating limits."""
    import numpy as np

    data = ieee.copy()
    data["minimum_post_voltage_pu"] = data["minimum_post_voltage_pu"].where(
        data["converged_intervals"].gt(0)
    )
    # The v1 summary grouped unsolved and solved violations together.
    # Only post-solver status can be reconstructed from that summary alone.
    counts = data.groupby("loading_scale", sort=True)[["intervals", "converged_intervals",
                                                        "network_feasible_intervals"]].sum()
    unsolved = counts["intervals"] - counts["converged_intervals"]
    solved_limit = counts["converged_intervals"] - counts["network_feasible_intervals"]
    if (unsolved < 0).any() or (solved_limit < 0).any():
        raise ValueError("inconsistent IEEE 33-bus convergence and feasibility counts")
    x = np.arange(len(counts))
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.6, 5.4),
                                     gridspec_kw={"height_ratios": (1.35, 1)},
                                     constrained_layout=True)
    colors = ["#1e5784", "#07765e", "#bc6125"]
    for i, case in enumerate(sorted(data.case.unique(), key=lambda value: int(value.split("_")[0][1:]))):
        part = data[data.case.eq(case)].set_index("loading_scale").reindex(counts.index)
        top.plot(x + (i-1)*.11, part["minimum_post_voltage_pu"], linestyle="none",
                 marker=["o","s","^"][i%3], markersize=5.8, color=colors[i%3], label=case.split("_")[0])
    top.axhline(vmin, color="#6a3856", linestyle="--", linewidth=1.1, label=f"Limit {vmin:g} p.u.")
    top.set_ylabel("Minimum voltage (p.u.)")
    top.set_title("Converged post-screen states", loc="left", fontsize=11, fontweight="bold")
    top.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=2)
    top.margins(y=.25)
    for i, missing in enumerate(unsolved.eq(counts.intervals)):
        if missing:
            top.text(i, .38, "Unsolved", ha="center", va="center", color="#555c69",
                     fontsize=8, transform=top.get_xaxis_transform())
    base = np.zeros(len(x))
    for label, series, color in [
        ("Feasible", counts.network_feasible_intervals, "#147461"),
        ("Converged, failed limits", solved_limit, "#ba5622"),
        ("Unsolved", unsolved, "#596579"),
    ]:
        bottom.bar(x, series, bottom=base, color=color, width=.66, label=label)
        for k, n in enumerate(series):
            if n > .15*counts.intervals.iloc[k]:
                bottom.text(k, base[k]+n/2, str(int(n)), ha="center", va="center", color="white",
                            fontsize=9.5, fontweight="bold")
        base += series.to_numpy()
    bottom.set_ylim(0, 1.25*max(base))
    bottom.set_xticks(x, [f"{v:.2f}" for v in counts.index])
    bottom.set_xlabel("IEEE 33-bus loading multiplier")
    bottom.set_ylabel("Interval count")
    bottom.legend(frameon=False, loc="upper center", ncol=3, fontsize=8.5)
    bottom.set_title("Post-screen outcomes across cases", loc="left", fontsize=11, fontweight="bold")
    for axis in (top, bottom):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce1e7", linewidth=.6)
    fig.savefig(path, dpi=280)
    plt.close(fig)


def generate_report(root:Path|None=None)->dict[str,Path]:
    root=root or extension_root(); tables=root/"tables"; figures=root/"figures"; final=root/"final"
    for directory in (tables,figures,final): directory.mkdir(parents=True,exist_ok=True)
    sources={
        "market_ablation":_read(root/"market_ablation"/"market_ablation_summary.csv"),
        "market_paired":_read(root/"market_ablation"/"market_ablation_paired.csv"),
        "risk_pareto":_read(root/"risk_pareto"/"risk_pareto_summary.csv"),
        "ieee33":_read(root/"ieee33"/"ieee33_summary.csv"),
        "scalability":_read(root/"scalability"/"scalability_summary.csv"),
        "tamper":_read(root/"tamper"/"tamper_experiment_summary.csv"),
    }
    table_paths=[]
    for name,frame in sources.items():
        path=tables/f"Table_TSG_{name}.csv"; frame.to_csv(path,index=False); table_paths.append(path)
    figure_paths=[]
    pareto=sources["risk_pareto"]
    if not pareto.empty:
        fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(pareto["daily_cost_mean"],pareto["daily_cost_p95"])
        for row in pareto.itertuples(index=False): ax.annotate(row.setting_id,(row.daily_cost_mean,row.daily_cost_p95),fontsize=7)
        ax.set_xlabel("Mean daily grid cost"); ax.set_ylabel("95th-percentile daily grid cost"); ax.grid(True,alpha=.3); fig.tight_layout()
        path=figures/"Figure_TSG_risk_cost_pareto.png"; fig.savefig(path,dpi=220); plt.close(fig); figure_paths.append(path)
    scale=sources["scalability"]
    if not scale.empty:
        fig,ax=plt.subplots(figsize=(7,5)); labels=[f"{r.study}:M{r.microgrids}/S{r.scenarios}/H{r.horizon}" for r in scale.itertuples(index=False)]
        ax.bar(range(len(scale)),scale["runtime_p95_ms"]); ax.set_xticks(range(len(scale)),labels,rotation=75,ha="right",fontsize=7); ax.set_ylabel("p95 wall runtime (ms)"); fig.tight_layout()
        path=figures/"Figure_TSG_scalability.png"; fig.savefig(path,dpi=220); plt.close(fig); figure_paths.append(path)
    ieee=sources["ieee33"]
    if not ieee.empty:
        path = figures / "Figure_TSG_ieee33_voltage.png"
        plot_ieee33_summary(ieee, path)
        figure_paths.append(path)
    tamper=sources["tamper"]
    if not tamper.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        detected = pd.to_numeric(
            tamper["detected"],
            errors="coerce",
        ).astype(float)
        trials = pd.to_numeric(
            tamper["trials"],
            errors="coerce",
        ).astype(float)
        rate = detected.div(
            trials.where(trials.ne(0.0))
        ).fillna(0.0)
        ax.bar(range(len(tamper)), rate)
        ax.set_xticks(
            range(len(tamper)),
            tamper["attack"],
            rotation=75,
            ha="right",
            fontsize=7,
        )
        ax.set_ylabel("Detection rate")
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        path=figures/"Figure_TSG_tamper_detection.png"; fig.savefig(path,dpi=220); plt.close(fig); figure_paths.append(path)
    # Freeze raw extension outputs, tables, figures, and the exact extension
    # source/configuration inputs.  Final status/report files are excluded to
    # avoid circular self-hashing.
    manifest=final/"TSG_EXTENSION_MANIFEST.csv"
    manifest_rows=[]
    result_files=[path for path in root.rglob("*") if path.is_file() and path != manifest and final not in path.parents]
    repo=Path(__file__).resolve().parents[3]
    source_files=[]
    for relative in ("src/objective3/tsg_extension","scripts/tsg_extension","tests/tsg_extension","configs/tsg_extension"):
        source_files.extend(path for path in (repo/relative).rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc")
    theory=repo/"docs"/"TSG_THEORETICAL_PROPERTIES.md"
    if theory.is_file(): source_files.append(theory)
    for artifact_class,path in [("result",p) for p in sorted(result_files)]+[("source",p) for p in sorted(set(source_files))]:
        manifest_rows.append({"artifact_class":artifact_class,"path":str(path.resolve()),"sha256":sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size})
    pd.DataFrame(manifest_rows).to_csv(manifest,index=False)

    gates=evaluate_extension_gates(root); gates_path=final/"TSG_EXTENSION_GATES.csv"; gates.to_csv(gates_path,index=False)
    technical=gates.loc[gates["gate_id"].ne("T15")]
    report=final/"FINAL_TSG_EXTENSION_REPORT.md"
    report_text=("# IEEE Transactions Extension Report\n\n"+f"Technical gates passed: **{int(technical['status'].eq('PASS').sum())}/{len(technical)}**.\n\n"+"## Gate status\n\n"+gates.to_markdown(index=False)+"\n")
    report.write_text(report_text,encoding="utf-8")
    status={"schema_version":"objective3.tsg-extension-status.v1","technical_gate_count":14,"passing_technical_gate_count":int(technical['status'].eq('PASS').sum()),"pipeline_status":"SUCCESS" if technical['status'].eq('PASS').all() else "INCOMPLETE","manual_review":gates.loc[gates.status.eq('MANUAL_REVIEW')].to_dict('records'),"manifest_rows":len(manifest_rows)}
    status_path=final/"tsg_extension_status.json"; write_json(status_path,status)
    return {"report":report,"gates":gates_path,"manifest":manifest,"status":status_path}
