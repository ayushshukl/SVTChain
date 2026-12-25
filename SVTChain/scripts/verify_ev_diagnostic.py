#!/usr/bin/env python3
"""Independent checks of the targeted EV diagnostic, without loading a trained model."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from _bootstrap import ROOT
from objective3.provenance_paths import resolve_path, matches_archived_sha256


def check(ok: bool, issue: str) -> None:
    if not ok:
        raise ValueError(issue)


def close(a, b, tag):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12, err_msg=tag)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "results_validation/ev_forecasting"
    c = json.loads((root / "configs/ev_event_validation.yaml").read_text())
    meta = json.loads((path / "run_metadata.json").read_text())
    def read(name, **kwargs):
        return pd.read_csv(path / ("ev_event_" + name + ".csv"), **kwargs)
    manifest = path / "artifact_manifest.csv"
    check(sha256(manifest.read_bytes()).hexdigest() == meta["artifact_manifest_sha256"], "manifest")
    files = pd.read_csv(manifest)
    for r in files.itertuples():
        f = resolve_path(path / r.path)
        check(f.stat().st_size == r.bytes and sha256(f.read_bytes()).hexdigest()==r.sha256, r.path)
    for filename, key in [
        ("src/objective3/validation/ev_event_benchmarks.py", "implementation_sha256"),
        ("scripts/16_run_ev_event_benchmarks.py", "entrypoint_sha256"),
        ("configs/ev_event_validation.yaml", "config_sha256"),
    ]:
        check(matches_archived_sha256(root / filename, meta[key]), key)
    digest = sha256()
    for f in sorted((root/"datasets/ACN-Data-Static").rglob("*.csv.gz"), key=lambda p: p.as_posix()):
        digest.update(f.relative_to(root).as_posix().encode())
        digest.update(sha256(f.read_bytes()).digest())
    check(digest.hexdigest()==meta["acn_inputs_sha256"], "source ACN files")
    print("Verified implementation, configuration, ACN input hashes and",len(files),"outputs")
    src, rows, targets = read("source_pool"), read("session_lineage"), read("targets")
    check(src.source_session_id.is_unique and rows.instance_id.is_unique,"duplicate IDs")
    check(all((root / "datasets" / item).is_file() for item in src.source_file),"missing raw trace")
    check(src.source_file.is_unique,"reused raw trace")
    use = src.loc[src.block.ne("quarantine")]
    check(use.groupby("source_day").block.nunique().max()==1, "overlapping native dates")
    labels = ["train", "calibration", "threshold", "test"]
    for site, g in use.groupby("source_site"):
        check(g.sort_values("source_day").block.drop_duplicates().tolist()==labels,site)
    check(src.native_arrival.str[:10].eq(src.source_day).all(), "source file day mismatch")
    cross = rows.merge(src, on=["source_session_id","source_site","source_day","block"],
                       how="inner", validate="many_to_one")
    check(len(cross)==len(rows), "unaccounted native source")
    check(rows.groupby("source_session_id").block.nunique().max()==1, "shared ID")
    check(rows.groupby("source_day").block.nunique().max()==1, "shared date")
    print("Pools", src.groupby("block").size().to_dict(), "cross-block IDs and dates", 0, 0)
    for key in ["arrival","departure","rebased_arrival","rebased_departure"]:
        rows[key] = pd.to_datetime(rows[key], utc=True, format="mixed")
    slot = pd.Timedelta(minutes=c["slot_minutes"])
    check(rows.arrival.eq(rows.rebased_arrival.dt.ceil(slot)).all(), "arrival alignment")
    check(rows.departure.eq(rows.rebased_departure.dt.floor(slot)).all(), "departure alignment")
    cap = (rows.departure - rows.arrival).dt.total_seconds() / 3600 * rows.max_charging_kw
    keep = (cap + 1e-9 >= rows.requested_energy_kwh) & (rows.departure > rows.arrival)
    check(keep.eq(rows.included).all(), "alignment eligibility")
    print("Counts by phase and eligibility")
    print(rows.groupby(["block", "included"]).size().to_string())
    targets["timestamp"] = pd.to_datetime(targets.timestamp,utc=True)
    keys = ["timestamp","microgrid_id"]
    check(not targets.duplicated(keys).any(), "duplicate targets")
    check(targets.groupby("microgrid_id").timestamp.apply(lambda s: s.diff().dropna().eq(slot).all()).all(), "target timeline")
    obs = rows.loc[keep].rename(columns={"arrival":"timestamp","block":"data_partition"})
    checkkeys = keys + ["data_partition"]
    expected = obs.groupby(checkkeys).size()
    got = targets.set_index(checkkeys).arrival_count
    check(expected.sum()==got.sum(), "counts")
    check(got.eq(expected.reindex(got.index, fill_value=0)).all(), "event reconstruction")
    check(targets.arrival_count.gt(0).astype(int).eq(targets.arrival_event).all(), "binary labels")
    splits = read("split_audit")
    for r in splits.itertuples():
        for first, second in zip(labels[:-1], labels[1:], strict=True):
            check(pd.Timestamp(getattr(r, first+"_last_target")) < pd.Timestamp(getattr(r, second+"_first_origin")), "overlap in assignment")
        for label in labels:
            mask = targets.timestamp.between(pd.Timestamp(getattr(r,label+"_first_target")), pd.Timestamp(getattr(r,label+"_last_target")))
            check(targets.loc[mask, "data_partition"].eq(label).all(), "target block")
            check(mask.sum() == getattr(r, label+"_rows"), "block row count")
            check(targets.loc[mask, "arrival_event"].sum()==getattr(r, label+"_events"), "block event count")
    print("Aligned targets verified",len(targets),"split checks",len(splits))
    scored = targets[targets.data_partition=="test"]
    y = scored.set_index(keys).arrival_event
    cols = ["forecast_origin","target_timestamp","microgrid_id","model","component_model",
            "horizon_step","threshold","actual","predicted_label","calibrated_probability","raw_probability"]
    d = read("predictions",usecols=cols,dtype={"model":"category","microgrid_id":"category","component_model":"category"},float_precision="round_trip")
    d["day"] = d.target_timestamp.str.slice(0,10)
    d["timestamp"] = pd.to_datetime(d.target_timestamp, utc=True)
    check((d.timestamp-pd.to_datetime(d.forecast_origin,utc=True)).eq(d.horizon_step*slot).all(), "horizons")
    metric_key = ["model","microgrid_id","horizon_step"]
    check(not d.duplicated([*metric_key,"timestamp"]).any(), "nonunique predictions")
    check(d.calibrated_probability.between(0,1).all(), "probabilities")
    check((d.calibrated_probability>=d.threshold).eq(d.predicted_label).all(), "thresholded labels")
    check(np.array_equal(y.reindex(pd.MultiIndex.from_frame(d[keys])).to_numpy(), d.actual.to_numpy()), "target disagreement")
    forecast_steps = len(scored.timestamp.unique())
    expected_rows = sum((forecast_steps-h)*scored.microgrid_id.nunique() for h in c["horizon_steps"])
    check(d.groupby("model",observed=True).size().eq(expected_rows).all(), "incomplete predictions")
    tuning = read("validation_thresholds", float_precision="round_trip")
    selected = tuning.sort_values(["validation_f1","validation_recall","validation_brier_score","model"],
        ascending=[False,False,True,True]).drop_duplicates("horizon_step").set_index("horizon_step").sort_index()
    selected_key = "validation_selected_ensemble"
    for h, r in selected.iterrows():
        a = d.loc[d.model.eq(selected_key) & d.horizon_step.eq(h)].sort_values(keys)
        b = d.loc[d.model.eq(r.model) & d.horizon_step.eq(h)].sort_values(keys)
        check(a.component_model.eq(r.model).all(), "wrong model")
        check(a.threshold.eq(r.threshold).all(), "wrong threshold")
        close(a.calibrated_probability,b.calibrated_probability, "selected probabilities")
    for r in tuning.itertuples(index=False):
        sample = d.loc[d.model.eq(r.model) & d.horizon_step.eq(r.horizon_step)]
        check(len(sample)>0 and sample.threshold.eq(r.threshold).all(), "threshold export")
        prob = np.clip(sample.raw_probability.to_numpy(),1e-6,1-1e-6)
        if not r.platt_identity:
            z = r.platt_intercept + r.platt_coefficient*np.log(prob/(1-prob))
            prob = 1/(1+np.exp(-np.clip(z,-35.,35.)))
        close(prob,sample.calibrated_probability,"Platt map")
    print("Prediction rows",len(d),"per model",expected_rows)
    print("Validation-only selection")
    print(selected[["model","threshold","validation_f1"]].to_string())
    bins = read("calibration_bins").set_index(["model","bin_index"])
    errors = []
    for by, table_name in [(metric_key, "metrics_per_mg_horizon"), ("model", "metrics_aggregate")]:
        tab = read(table_name).set_index(by)
        groups = d.groupby(by, observed=True)
        check(tab.index.is_unique and len(tab)==len(groups), "summary coverage")
        for idx,g in groups:
            actual = g.actual.to_numpy()
            p = g.calibrated_probability.to_numpy()
            label = g.predicted_label.to_numpy()
            tp = (actual * label).sum()
            fp = label.sum()-tp
            fn = actual.sum()-tp
            tn = len(g)-tp-fp-fn
            codes = np.searchsorted(c["calibration_bins"][1:-1],p,side="right")
            if by=="model":
                for i in np.unique(codes):
                    hit = codes==i
                    observed = bins.loc[(idx,i)]
                    close([hit.sum(), p[hit].mean(),actual[hit].mean(),actual[hit].sum()],
                          [observed.rows,observed.mean_probability,observed.observed_event_rate,observed.events], "calibration")
            metrics = dict(rows=len(g), events=actual.sum(), event_rate=actual.mean(),
                predicted_positive_rows=label.sum(), true_positive=tp, false_positive=fp,
                false_negative=fn, true_negative=tn, brier_score=np.mean((p-actual)**2),
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn),
                expected_calibration_error=np.abs(np.bincount(codes,weights=actual-p)).sum()/len(g))
            for k, value in metrics.items():
                errors.append(abs(value-tab.loc[idx,k]))
        print(table_name, len(tab), "rows checked")
    cells = read("metrics_per_mg_horizon").groupby("model")
    for k in ["precision","recall","f1","brier_score","expected_calibration_error"]:
        close(cells[k].mean().reindex(tab.index),tab["macro_"+k], "macro "+k)
    pub = pd.read_csv(path/"ev_event_benchmark_table.csv").set_index("model")
    close(pub.to_numpy(), tab.loc[pub.index,pub.columns].to_numpy(),"printed EV summary")
    check(max(errors)<1e-12, "metric error")
    print("Maximum absolute metric error",max(errors),"bins",len(bins))
    print(tab[["precision","recall","f1","brier_score","expected_calibration_error"]].to_string())
    d["tp"] = d.actual*d.predicted_label
    d["brier"] = (d.actual-d.calibrated_probability)**2
    d["n"] = 1
    sums = d.groupby(["model","day"],observed=True)[["tp","actual","predicted_label","brier","n"]].sum()
    boot = read("paired_day_bootstrap").set_index(["candidate_model","metric"])
    base = "legacy_hgb_fixed_0p5"
    rng = np.random.default_rng(c["seed"]+991)
    deltas = []
    alpha = (1-c["bootstrap_confidence"])/2
    for key in sorted(set(d.model)-{base}):
        days = len(sums.loc[key])
        # Rebuild the sampled clusters as integer multiplicities per calendar date.
        weights = np.vstack([np.bincount(rng.choice(days, size=days, replace=True), minlength=days)
                             for _ in range(c["bootstrap_replicates"])])
        def scores(model):
            tp, count, nlabel, brier, n = (weights @ sums.loc[model].to_numpy()).T
            return np.array([2*tp/np.maximum(1,count+nlabel),tp/np.maximum(1,count),-brier/n])
        for metric,v in zip(["f1_difference","recall_difference","brier_reduction"],scores(key)-scores(base), strict=True):
            row = boot.loc[(key,metric)]
            check(row.cluster_count==days, "resampling units")
            expected = np.array([v.mean(), *np.quantile(v,[alpha,1-alpha])])
            deltas.append(np.max(np.abs(expected-[row.estimate_mean,row.ci_lower,row.ci_upper])))
    check(len(deltas)==len(boot) and max(deltas)<1e-12,"bootstrap mismatch")
    print("Paired intervals", len(deltas), "maximum absolute difference", max(deltas))
    print(boot.loc[selected_key][["estimate_mean","ci_lower","ci_upper"]].to_string())
    print("EV diagnostic verification passed")


if __name__ == "__main__":
    main()
