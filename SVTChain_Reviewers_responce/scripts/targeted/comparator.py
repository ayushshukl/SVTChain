"""Match a published buyer sharing key to native C10 schedules. No optimization or live settlement."""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "src"))
from objective3.market.mpc_consistent import mpc_consistent_buyer_quantity, mpc_consistent_seller_quantity
from objective3.market.pricing import P2PPricePolicy, RiskAwarePricePolicy
from objective3.network.gauss_seidel import ReferenceRadialNetwork
from objective3.network.screening import NetworkTrade, screen_trades
from objective3.settlement.accounting import settle_delivered_trade
from objective3.settlement.delivered_energy import meter_approved_trade

OUT = ROOT / "results_targeted/comparator"
ARCHIVE = ROOT / "results_transaction_authoritative/intermediate"
PLAN = ARCHIVE / "novelty_case_interval_results.csv"
NETWORK = ARCHIVE / "novelty_network_validated_trades.csv"
C9 = "C9_SCENARIO_CVAR_MPC"
C10 = "C10_DC_JOINT_RISK_P2P"
MG = tuple(f"MG{i}" for i in range(1,6))
DT = .25
RULES = ("weighted_physical","pro_rata_physical","weighted_capped","pro_rata_capped")
FIELDS = ("scheduled_kwh","pv_available_kwh","local_pv_used_kwh","pretrade_deficit_kwh",
          "pretrade_surplus_kwh","planned_buy_kwh","planned_sell_kwh","forecast_uncertainty_width_kwh",
          "buyer_urgency")
PRICE_FIELDS = ("energy_price_microcurrency_per_kwh","seller_credit_microcurrency",
                "buyer_payment_microcurrency","network_charge_microcurrency",
                "buyer_savings_microcurrency","seller_premium_microcurrency")


def check(cond, message):
    if not cond:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def pro_rata(offers, bids):
    """Balegamire and Gautier (2025) Eq. (12), applied to eligible net consumption.

    The bilateral decomposition is an adaptation. Dispatch sellers in the
    project's ask/identifier order (all asks equal) and visit largest shares
    first. No priority floor or weight modifies a positive buyer share.
    """
    check(all(math.isfinite(x) and x >= 0 for x in [*offers.values(), *bids.values()]),"invalid market quantity")
    sellers = {i:x for i,x in offers.items() if x>0}
    buyers = {i:x for i,x in bids.items() if x>0}
    check(not sellers.keys() & buyers.keys(), "inconsistent buyer and seller roles")
    demand = sum(buyers.values())
    shared = min(sum(sellers.values()), demand)
    if shared == 0:
        return []
    pairs = []
    for i in sorted(buyers,key=lambda k:(-buyers[k], k)):
        due = shared * buyers[i]/demand
        for j in sorted(sellers):
            val = min(sellers[j],due)
            if val > 1e-9:   # native matcher precision
                pairs.append((j,i,val))
                sellers[j] -= val
                due -= val
        check(abs(due)<1e-8, "buyer pro-rata target not met")
    return pairs


def load():
    data = {C9:{},C10:{}}
    fingerprints = set()
    with PLAN.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            case = row["case"]
            if case not in data:
                continue
            t,m = row["timestamp"],row["microgrid_id"]
            fingerprints.add(row["scenario_fingerprint_sha256"])
            check(row["seed"]=="20260812" and m in MG and (t,m) not in data[case],"invalid native schedule")
            data[case][t,m] = tuple(float(row[k]) for k in FIELDS)
    times = sorted(set(t for t,m in data[C10]))
    planned = pd.date_range("2019-01-01T00:00:00-08:00", periods=2880, freq="15min")
    check(len(fingerprints)==1 and all(len(x)==14400 for x in data.values()),"incomplete or mismatched source")
    check(list(pd.to_datetime(times))==list(planned),"C10 timeline mismatch")
    check(data[C10]==data[C9],"C9 and C10 market inputs differ")
    sites = {k:dict(zip(FIELDS,val,strict=True)) for k,val in data[C10].items()}
    native = {C9:defaultdict(list),C10:defaultdict(list)}
    with NETWORK.open(encoding="utf-8-sig") as f:
        for x in csv.DictReader(f):
            if x["case"] in native and x["network_record_type"]=="trade":
                check(x["scenario_fingerprint_sha256"] in fingerprints and x["timestamp"] in times,
                      "trade source mismatch")
                native[x["case"]][x["timestamp"]].append((x["seller_id"],x["buyer_id"],float(x["proposed_kwh"])))
    return times, sites, native, fingerprints.pop()


class MemoFeeder(ReferenceRadialNetwork):
    """Cache only exact, unchanged input vectors on the fixed native feeder."""
    def __init__(self, config):
        super().__init__(config)
        self.cache = {}

    def evaluate(self, p, q):
        key = tuple((p[m],q[m]) for m in self.bus_ids)
        if key not in self.cache:
            self.cache[key] = super().evaluate(p,q)
        return self.cache[key]


def limits(rows,capped):
    if capped:
        return ({m:mpc_consistent_seller_quantity(r) for m,r in rows.items()},
                {m:mpc_consistent_buyer_quantity(r) for m,r in rows.items()})
    return tuple({m:(r[key] if r[key]>1e-10 else 0.) for m,r in rows.items()}
                 for key in ("pretrade_surplus_kwh","pretrade_deficit_kwh"))


def main():
    times,sites,native,fp = load()
    print("Verified shared C9/C10 market inputs",len(sites),fp,flush=True)
    cfg = [ROOT / "configs" / f"{name}.yaml" for name in ("market","risk_market","network")]
    market,risk,feeder = [json.loads(p.read_text()) for p in cfg]
    net = MemoFeeder(feeder)
    standard_price = P2PPricePolicy.from_mapping(market)
    risk_price = RiskAwarePricePolicy.from_mapping(market,risk)
    feed = standard_price.feed_in_tariff
    pf = feeder["assumptions"]["ev_power_factor_lagging"]
    rate_by_period = market["grid_tariff_usd_per_kwh"]
    intervals,flows,exchanges = [],[],[]
    for index,t in enumerate(times):
        if index % 480 == 0:
            print(f"Interval {index+1} of {len(times)}",flush=True)
        r = {m:sites[t,m] for m in MG}
        p = {m:(max(0.,x["local_pv_used_kwh"])-max(0.,x["scheduled_kwh"]))/DT for m,x in r.items()}
        q = {m:-max(0.,x["scheduled_kwh"])*math.tan(math.acos(pf))/DT for m,x in r.items()}
        hour = pd.Timestamp(t).hour
        tariff = rate_by_period["peak" if 16<=hour<21 else "shoulder" if 8<=hour<16 else "off_peak"]
        for rule in RULES:
            capped = rule.endswith("_capped")
            offers,bids = limits(r,capped)
            pairs = pro_rata(offers,bids) if rule.startswith("pro_rata") else native[C10 if capped else C9][t]
            requests = [NetworkTrade(f"{rule}-{index:04d}-T{j:06d}",s,b,kwh)
                        for j,(s,b,kwh) in enumerate(pairs,start=1)]
            result = screen_trades(net, requests, interval_hours=DT, base_active_kw=p,base_reactive_kvar=q,
                                   buyer_demand_in_base=True,ev_power_factor_lagging=pf)
            check(result.feasible and result.pre_result.converged,"infeasible or unresolved operating point")
            accepted = result.approved_trades
            sold,received = dict.fromkeys(MG,0.),dict.fromkeys(MG,0.)
            for a in accepted:
                b,s = a.buyer_id,a.seller_id
                sold[s] += a.approved_sent_kwh
                received[b] += a.received_kwh
                delivery = meter_approved_trade(a,t,source_kind="derived")[2]
                rates = dict(base=standard_price.clear_price(tariff, seller_min_price=feed,buyer_max_price=tariff),
                             risk=risk_price.clear_price(tariff,seller_min_price=feed,buyer_max_price=tariff,
                                seller_uncertainty_width_kwh=r[s]["forecast_uncertainty_width_kwh"],
                                buyer_uncertainty_width_kwh=r[b]["forecast_uncertainty_width_kwh"]))
                record = dict(timestamp=t,rule=rule,trade_id=a.trade_id,seller_id=s,buyer_id=b,
                              proposed_kwh=a.proposed_kwh,sent_kwh=a.approved_sent_kwh,received_kwh=a.received_kwh,
                              loss_kwh=a.loss_kwh,received_mwh=delivery.received_mwh,grid_rate=tariff)
                for price,rate in rates.items():
                    bill = settle_delivered_trade(delivery, unit_energy_price=rate,
                          network_charge_per_kwh=standard_price.network_charge_per_kwh,
                          grid_import_tariff=tariff,feed_in_tariff=feed)
                    record.update({price+"_"+k:getattr(bill,k) for k in PRICE_FIELDS})
                exchanges.append(record)
            for m,x in r.items():
                deficit,surplus = x["pretrade_deficit_kwh"], x["pretrade_surplus_kwh"]
                grid = max(0.,deficit-received[m])
                used = x["local_pv_used_kwh"]+sold[m]
                curtailed = max(0.,x["pv_available_kwh"]-used)
                residual = x["pv_available_kwh"]+received[m]+grid-sold[m]-x["scheduled_kwh"]-curtailed
                check(sold[m]<=offers[m]+1e-8 and received[m]<=bids[m]+1e-8,"eligible volume exceeded")
                check(abs(residual)<1e-7 and grid<=30*DT+1e-8,"site balance or import cap")
                flows.append(dict(timestamp=t,rule=rule,microgrid_id=m,scheduled_kwh=x["scheduled_kwh"],
                                  pv_kwh=x["pv_available_kwh"],local_pv_kwh=x["local_pv_used_kwh"],
                                  deficit_kwh=deficit,surplus_kwh=surplus,offer_kwh=offers[m],bid_kwh=bids[m],
                                  received_kwh=received[m],sent_kwh=sold[m],curtailed_kwh=curtailed,grid_kwh=grid,
                                  grid_rate=tariff,grid_cost=grid*tariff,balance_residual_kwh=residual))
            post = result.post_result
            intervals.append(dict(timestamp=t,rule=rule,base_feasible=result.base_network_feasible,
                     feasible=result.feasible,factor=result.backoff_factor,total_loss_kwh=post.total_loss_kw*DT,
                     base_loss_kwh=result.base_result.total_loss_kw*DT,
                     active_residual_kwh=post.active_power_balance_residual_kw()*DT,
                     v_min_pu=post.min_voltage_pu,v_max_pu=post.max_voltage_pu,peak_current_a=post.max_current_a))
    OUT.mkdir(parents=True,exist_ok=True)
    files = []
    for name,rows in [("intervals",intervals),("sites",flows),("trades",exchanges)]:
        dest = OUT/f"{name}.csv.gz"
        pd.DataFrame(rows).to_csv(dest,index=False,compression=dict(method="gzip",mtime=0,compresslevel=4))
        files.append(dest)
        print(dest.name,len(rows))
    inputs = [PLAN,NETWORK,*cfg,Path(__file__).resolve()]
    meta = dict(schema="svtchain.archived-market-comparison.v1",python=platform.python_version(),source_case=C10,
          scenario_fingerprint_sha256=fp,n_interval=len(times),native_scale=1,step_hours=DT,
          rule_source="Balegamire and Gautier, Utilities Policy 96 (2025) 101995, Eq. (12).",
          doi="https://doi.org/10.1016/j.jup.2025.101995",distinct_solver_inputs=len(net.cache),
          schedule_fields_checked=list(FIELDS),inputs={p.relative_to(ROOT).as_posix():digest(p) for p in inputs},
          outputs={p.name:digest(p) for p in files})
    (OUT/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("AC feasible in every interval. Exact unique input vectors",len(net.cache))


if __name__=="__main__":
    main()
