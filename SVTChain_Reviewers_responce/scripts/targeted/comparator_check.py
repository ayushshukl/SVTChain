"""Reaggregate the saved benchmark and reconcile both controls with the source archive."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from comparator import ROOT, OUT, ARCHIVE, RULES, DT, C9, C10, digest, check

KEY = ["rule","timestamp"]
SITE = [*KEY,"microgrid_id"]


def same(a,b,desc,tol=1e-8):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,err_msg=desc)


def validate(s,i,t):
    check(len(s)==57600 and len(t)>0 and len(i)==11520,"invalid sizes")
    check(set(s.rule)==set(t.rule)==set(i.rule)==set(RULES),"rule coverage")
    check(not s.duplicated(SITE).any() and not i.duplicated(KEY).any() and t.trade_id.is_unique,"duplicate key")
    check((s.groupby(KEY).microgrid_id.nunique()==5).all(),"site coverage")
    check(i.base_feasible.all() and i.feasible.all() and i.active_residual_kwh.abs().max()<1e-6,"AC feasibility")
    check((i.v_min_pu>=.95).all() and (i.v_max_pu<=1.05).all() and (i.peak_current_a<=300.).all(),"AC margins")
    check(s.grid_kwh.min()>=0 and s.grid_kwh.max()<=30*DT+1e-7,"grid bounds")
    same(s.grid_kwh+s.local_pv_kwh+s.received_kwh,s.scheduled_kwh,"EV service",1e-7)
    same(s.local_pv_kwh+s.sent_kwh+s.curtailed_kwh,s.pv_kwh,"PV balance",1e-7)
    sched=s.groupby(["timestamp","microgrid_id"])
    for k in ("scheduled_kwh","local_pv_kwh","pv_kwh","deficit_kwh","surplus_kwh","grid_rate"):
        check(sched[k].nunique().eq(1).all(),"unmatched "+k)
    same(t.sent_kwh,t.received_kwh+t.loss_kwh,"trade balance")
    loss=t.groupby(KEY).loss_kwh.sum()
    ordered=i.set_index(KEY)
    same(loss.reindex(ordered.index,fill_value=0),(ordered.total_loss_kwh-ordered.base_loss_kwh).clip(lower=0),"incremental loss")
    for label in ("base","risk"):
        # Integer half-up rounding for nonnegative microcurrency without calling settlement.
        credit=(t.received_mwh*t[label+"_energy_price_microcurrency_per_kwh"]+500000)//1000000
        fee=(t.received_mwh*10000+500000)//1000000
        same(credit,t[label+"_seller_credit_microcurrency"],"credit",0)
        same(fee,t[label+"_network_charge_microcurrency"],"network fee",0)
        same(credit+fee,t[label+"_buyer_payment_microcurrency"],"settlement",0)
    for role,field in [("seller_id","sent_kwh"),("buyer_id","received_kwh"),("buyer_id","proposed_kwh")]:
        trades=t.rename(columns={role:"microgrid_id"}).groupby(SITE)[field].sum()
        values=trades.reindex(s.set_index(SITE).index,fill_value=0)
        if field=="proposed_kwh":
            s["buyer_proposed_kwh"]=values.to_numpy()
        else:
            same(values,s[field],"trade totals by site")
    totals=s.groupby(KEY)[["bid_kwh","offer_kwh"]].transform("sum")
    shared=totals.min(axis=1)
    expected=shared*s.bid_kwh/totals.bid_kwh.replace(0,np.nan)
    pr=s.rule.str.startswith("pro_rata")
    same(s.loc[pr,"buyer_proposed_kwh"],expected[pr].fillna(0),"Eq. (12) on eligible bids")
    for metric,cap in [("buyer_proposed_kwh","bid_kwh"),("sent_kwh","offer_kwh")]:
        check((s[metric]>=-1e-8).all() and (s[metric]<=s[cap]+1e-8).all(),metric+" bounds")
    by_time=s.groupby(KEY).agg(supply=("offer_kwh","sum"),demand=("bid_kwh","sum"),budget=("buyer_proposed_kwh","sum"))
    by_time["buyers"]=s.bid_kwh.gt(1e-7).groupby([s.rule,s.timestamp]).sum()
    by_time["competing"]=(by_time.buyers>1)&(by_time.supply>1e-7)&(by_time.supply<by_time.demand-1e-7)
    same(by_time.budget,by_time[["supply","demand"]].min(axis=1),"matching budget",1e-7)
    return by_time


def aggregate(s,i,t,comp):
    rows=[]
    by_mg=s.groupby(["rule","microgrid_id"])[["deficit_kwh","received_kwh","grid_kwh","grid_cost"]].sum()
    by_mg["deficit_coverage"]=by_mg.received_kwh/by_mg.deficit_kwh
    for name in RULES:
        x,y,z = [m[m.rule==name] for m in (s,i,t)]
        frac=by_mg.loc[name].deficit_coverage
        single=dict(rule=name,intervals=len(y),competing_intervals=comp.loc[name].competing.sum(),
                    trades=len(z),served_kwh=x.scheduled_kwh.sum(),p2p_sent_kwh=x.sent_kwh.sum(),
                    p2p_delivered_kwh=x.received_kwh.sum(),grid_import_kwh=x.grid_kwh.sum(),
                    peak_grid_kw=x.groupby("timestamp").grid_kwh.sum().max()/DT,
                    fairness_jain=frac.sum()**2/(len(frac)*sum(frac**2)),grid_energy_cost=x.grid_cost.sum(),
                    backoff_events=(y.factor<1).sum(),feasible_intervals=y.feasible.sum(),
                    full_state_i2r_loss_kwh=y.total_loss_kwh.sum(),max_balance_residual_kwh=x.balance_residual_kwh.abs().max())
        for price in ("base","risk"):
            bill={key:z[f"{price}_{key}_microcurrency"].sum()/1e6 for key in
                  ("buyer_payment","seller_credit","network_charge","buyer_savings","seller_premium")}
            rows.append(dict(**single,pricing=price,**bill,
                    procurement_usd=single["grid_energy_cost"]+bill["buyer_payment"],
                    total_external_and_network_cost=single["grid_energy_cost"]+bill["network_charge"]))
    return pd.DataFrame(rows),by_mg.reset_index()


def reconcile(summary,source):
    reference=pd.read_csv(source).set_index("case")
    rows=[]
    for case,rule,price in [(C9,"weighted_physical","base"),(C10,"weighted_capped","risk")]:
        observed=summary[(summary.rule==rule)&(summary.pricing==price)].iloc[0]
        for field in ["served_kwh","p2p_sent_kwh","p2p_delivered_kwh","grid_import_kwh","peak_grid_kw",
                      "fairness_jain","grid_energy_cost","backoff_events","full_state_i2r_loss_kwh",
                      "buyer_payment","seller_credit","network_charge","buyer_savings","seller_premium",
                      "total_external_and_network_cost"]:
            expected=reference.at[case,field]
            rows.append(dict(case=case,field=field,observed=observed[field],expected=expected,
                             absolute_error=abs(observed[field]-expected)))
    rec=pd.DataFrame(rows)
    same(rec.observed,rec.expected,"native archive replay")
    return rec


def differences(s,comp):
    pivot=s.pivot(index=["timestamp","microgrid_id"],columns="rule",values="received_kwh")
    out=[]
    for mode in ["physical","capped"]:
        a,b = "weighted_"+mode,"pro_rata_"+mode
        delta=pivot[a]-pivot[b]
        spread=delta.abs().groupby("timestamp").sum()/2
        out.append(pd.DataFrame(dict(cap=mode,weighted_minus_pro_rata_kwh=delta.groupby("timestamp").sum(),
                competing_buyers=comp.loc[a].competing,half_absolute_shift_kwh=spread,
                maximum_site_change_kwh=delta.abs().groupby("timestamp").max())).reset_index())
    return pd.concat(out,ignore_index=True)


def plot(mg):
    fig,ax=plt.subplots(1,2,figsize=(9.6,4.0),layout="constrained")
    x=mg.pivot(index="microgrid_id",columns="rule",values="received_kwh")*1000.
    for j,cap in enumerate(("physical","capped")):
        delta=x["weighted_"+cap]-x["pro_rata_"+cap]
        pos=np.arange(len(delta))
        ax[j].bar(pos,delta,.61,color=["#176c79" if v>0 else "#c16c33" for v in delta])
        for i,v in enumerate(delta):
            label="0" if abs(v)<1e-6 else f"{v:+.2f}"
            ax[j].annotate(label,xy=(i,v),xytext=(0,4 if v>=0 else -4),
                           textcoords="offset points",ha="center",va="bottom" if v>=0 else "top",fontsize=9)
        ax[j].axhline(0,color="#394850",lw=.9)
        ax[j].set_xticks(pos,delta.index)
        ax[j].set_title(["Physical offers and bids","MPC-capped offers and bids"][j],fontsize=11)
        ax[j].set_ylabel("Weighted minus pro rata (Wh)")
        ax[j].set_axisbelow(True)
        ax[j].grid(axis="y",alpha=.2)
        ax[j].margins(y=.15)
        ax[j].spines[["right","top"]].set_visible(False)
    fig.suptitle("Change in each microgrid’s 30-day P2P receipts",fontsize=13)
    for fmt in ("png","pdf"):
        fig.savefig(OUT/f"coverage.{fmt}",dpi=240,metadata={"CreationDate":None,"ModDate":None} if fmt=="pdf" else None)
    plt.close(fig)


def main():
    metadata=json.loads((OUT/"metadata.json").read_text())
    for folder,role in [(ROOT,"inputs"),(OUT,"outputs")]:
        for k,v in metadata[role].items():
            check(digest(folder/k)==v,"digest mismatch "+k)
    s,i,t=[pd.read_csv(OUT/(k+".csv.gz"),float_precision="round_trip") for k in ("sites","intervals","trades")]
    comp=validate(s,i,t)
    summary,mg=aggregate(s,i,t,comp)
    source=ARCHIVE/"novelty_case_metrics.csv"
    rec=reconcile(summary,source)
    shifts=differences(s,comp)
    files={"summary":summary,"site_totals":mg,"archive_checks":rec,"shifts":shifts}
    for k,v in files.items():
        v.to_csv(OUT/(k+".csv"),index=False)
    plot(mg)
    outputs=[OUT/(k+".csv") for k in files]+[OUT/f"coverage.{f}" for f in ("pdf","png")]
    inputs=[Path(__file__).resolve(),source,OUT/"metadata.json"]
    (OUT/"checks.json").write_text(json.dumps(dict(max_archive_error=rec.absolute_error.max(),
        inputs={p.relative_to(ROOT).as_posix():digest(p) for p in inputs},
        outputs={p.name:digest(p) for p in outputs}),indent=2)+"\n")
    print(summary.to_string(index=False))
    print("Maximum absolute control discrepancy",rec.absolute_error.max())
    print(shifts.groupby("cap").agg({"competing_buyers":"sum","half_absolute_shift_kwh":"sum",
             "maximum_site_change_kwh":"max"}).to_string())
    print("All checks passed")


if __name__=="__main__":
    main()
