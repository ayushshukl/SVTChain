"""Check every archived market pair and replace only the affected condition when requested."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts/targeted')]
from replay_market import (
    AFFECTED, C9, C10, CFG, OUT, SOURCE, INDEX, PLAN_FIELDS, PLAN_IDS, compare_plans, digest,
)
from objective3.experiments import CaseRunArtifacts
from objective3.tsg_extension.market_ablation import summarize_market_ablation

ARCHIVE = ROOT / 'results_tsg_extension/market_ablation'
PAIR = ['seed','stress_name','evaluation_days']
KEY = PAIR+['case']
GATES = ['reliability_gate','deadline_gate','conservation_gate','pv_limit_gate','network_gate','settlement_gate']
INTERVALS = ['case'] + INDEX + PLAN_FIELDS + PLAN_IDS + ['p2p_sent_kwh','p2p_delivered_kwh','grid_import_kwh']
NETWORK = ['case','network_record_type','proposed_kwh','approved_sent_kwh','received_kwh','unit_energy_price']
DELTA_FIELDS = ['planned_realized_trade_gap_kwh','p2p_delivered_kwh','grid_import_kwh','grid_energy_cost',
                'peak_grid_kw','trade_count','rejected_trade_count','rejection_fraction','fairness_jain',
                'seller_overcommitment_kwh','buyer_overcommitment_kwh','proposed_trade_kwh','approved_trade_kwh',
                'network_backoff_kwh','wrong_role_count','role_switch_count','p2p_price_std',
                'served_kwh','unmet_kwh','reliability','deadline_completion_rate']


def validate_gates(m):
    if len(m)!=2 or set(m.case)!={C9,C10}:
        raise ValueError('market case missing or duplicated')
    if not all(pd.api.types.is_bool_dtype(m[k]) for k in GATES+['feasible_gate']):
        raise ValueError('gate outcome must be Boolean')
    expected = pd.DataFrame(dict(
        reliability_gate=m.reliability.ge(.999999),deadline_gate=m.deadline_completion_rate.ge(.999999),
        conservation_gate=(m.energy_identity_error_kwh.le(1e-8) & m.interval_energy_balance_error_kwh.le(1e-6)
                           & np.isfinite(m.full_state_power_balance_residual_max_kwh) &
                           m.full_state_power_balance_residual_max_kwh.le(1e-6)),
        pv_limit_gate=m.pv_limit_violation_kwh.le(1e-8),
        network_gate=(m.network_screening_executed & m.post_screen_violations.eq(0) &
                      m.infeasible_network_intervals.eq(0)),
        settlement_gate=m.settlement_residual.fillna(0.0).abs().le(1e-8),
    ))
    if not expected.equals(m[GATES]) or not expected.all(axis=1).equals(m.feasible_gate):
        raise ValueError('stored gates and metric thresholds differ')


def validate_metrics(frame, market, trade_rows):
    if not len(frame)==1440 or not frame.groupby('microgrid_id').size().eq(288).all():
        raise ValueError('incomplete schedule')
    sold, received = frame.p2p_sent_kwh, frame.p2p_delivered_kwh
    tariff = pd.to_datetime(frame.timestamp).dt.hour
    prices = np.select([tariff.between(16,20),tariff.between(8,15)],[.28,.18],default=.12)
    allocations = frame.groupby('microgrid_id')[['p2p_delivered_kwh','pretrade_deficit_kwh']].sum()
    d = allocations[allocations.pretrade_deficit_kwh.gt(1e-12)]
    ratio = d.p2p_delivered_kwh/d.pretrade_deficit_kwh
    jain = np.nan if d.p2p_delivered_kwh.sum()<=1e-12 else ratio.sum()**2/(len(ratio)*(ratio**2).sum())
    gap = (sold-frame.planned_sell_kwh).abs().sum()+(received-frame.planned_buy_kwh).abs().sum()
    n_rejected = (trade_rows.approved_sent_kwh<=CFG['numeric_tolerance_kwh']).sum()
    computed = dict(planned_realized_trade_gap_kwh=gap, approved_trade_kwh=sold.sum(),
                    p2p_delivered_kwh=received.sum(), grid_import_kwh=frame.grid_import_kwh.sum(),
                    peak_grid_kw=4*frame.groupby('timestamp').grid_import_kwh.sum().max(),
                    grid_energy_cost=(prices*frame.grid_import_kwh).sum(), trade_count=len(trade_rows),
                    rejected_trade_count=n_rejected,fairness_jain=jain)
    for key, value in computed.items():
        np.testing.assert_allclose(value, market[key], atol=1e-8, rtol=0, equal_nan=True,err_msg=key)
    np.testing.assert_allclose(received.sum(),trade_rows.received_kwh.sum(),atol=1e-8,rtol=0)
    return allocations.assign(share_of_deficit=allocations.p2p_delivered_kwh/
                              allocations.pretrade_deficit_kwh.where(allocations.pretrade_deficit_kwh.gt(1e-12)))


def verify_corrected_ledgers(files):
    """Match executed bilateral trades to integer settlement on both revised cases."""
    keys = ['timestamp','case','trade_id','buyer_id','seller_id']
    amounts = ['sent_mwh','received_mwh','loss_mwh','buyer_payment_microcurrency',
               'seller_credit_microcurrency','network_charge_microcurrency']
    records=[]
    for folder in files:
        net = pd.read_csv(folder/'network_validated_trades.csv.gz',
                           usecols=keys+['network_record_type','approved_sent_kwh','received_kwh'])
        paid = pd.read_csv(folder/'settlement.csv.gz', usecols=keys+amounts)
        if paid.empty or not all(pd.api.types.is_integer_dtype(paid[key]) for key in amounts):
            raise ValueError('revised ledger must use integer mWh and microcurrency')
        executed = net[net.network_record_type.eq('trade') & net.approved_sent_kwh.gt(0)]
        audit = executed.merge(paid, how='outer', on=keys, validate='one_to_one', indicator=True)
        if not audit._merge.eq('both').all() or audit.case.nunique()!=1:
            raise ValueError('unlinked revised settlement')
        energy = abs(audit.sent_mwh-audit.received_mwh-audit.loss_mwh)
        money = abs(audit.buyer_payment_microcurrency-audit.seller_credit_microcurrency-audit.network_charge_microcurrency)
        if energy.max() or money.max():
            raise ValueError('revised settlement residual')
        err_sent = abs(audit.sent_mwh*1e-6-audit.approved_sent_kwh).max()
        err_received = abs(audit.received_mwh*1e-6-audit.received_kwh).max()
        if max(err_sent,err_received)>5.001e-7:
            raise ValueError('network and ledger differ beyond energy rounding')
        records.append(dict(case=audit.case.iloc[0],executed_trades=len(executed),ledger_rows=len(paid),
                            max_energy_residual_mWh=energy.max(),max_cash_residual_microcurrency=money.max(),
                            max_sent_abs_error_kwh=err_sent,max_received_abs_error_kwh=err_received))
    return pd.DataFrame(records)


def check_pair(seed, stress, *, revised):
    req = {}
    if revised and stress==AFFECTED:
        fresh = OUT / f'seed_{seed}'
        c10 = SOURCE / f'seed_{seed}' / AFFECTED
        files = [fresh, c10]
        tag = 'corrected_shared_plan'
        ext = '.csv.gz'
        meta = json.loads((fresh/'metadata.json').read_text())
        other = json.loads((c10/'metadata.json').read_text())
        if meta['source_metadata_sha256']!=digest(c10/'metadata.json'):
            raise ValueError('C10 changed after market replay')
        for folder, hashes in [(fresh,meta['outputs']), (c10,other['artifacts'])]:
            for name, h in hashes.items():
                if digest(folder/name)!=h:
                    raise ValueError(f'invalid source digest {folder/name}')
    else:
        tag = 'archive'
        files = [ARCHIVE/f'seed_{seed}'/stress]
        ext = '.csv'
    def read(key, suffix, columns=None):
        frames = []
        for folder in files:
            path = folder / (key+suffix)
            req[path.relative_to(ROOT).as_posix()] = digest(path)
            frames.append(pd.read_csv(path, usecols=columns, low_memory=False))
        return pd.concat(frames,ignore_index=True)
    intervals = read('case_interval_results',ext,INTERVALS)
    network = read('network_validated_trades',ext,NETWORK)
    metrics = read('case_metrics','.csv')
    if not metrics.seed.eq(seed).all():
        raise ValueError('unexpected seed')
    validate_gates(metrics)
    groups = {case:intervals[intervals.case.eq(case)] for case in (C9,C10)}
    checks = compare_plans(groups[C9],groups[C10]).assign(seed=seed,stress_name=stress,source=tag)
    dummy = pd.DataFrame()
    art = CaseRunArtifacts(intervals=intervals,sessions=dummy,metrics=metrics,network=network,
                           settlement=dummy,runtime=dummy)
    summary = summarize_market_ablation(art,seed=seed,stress_name=stress,days=CFG['evaluation_days'])
    allocations = []
    for case in (C9,C10):
        case_net = network[network.case.eq(case)]
        if case_net.network_record_type.eq('interval_state').sum()!=288:
            raise ValueError('missing network intervals')
        tr = case_net[case_net.network_record_type.eq('trade')]
        row = summary[summary.case.eq(case)].iloc[0]
        shares = validate_metrics(groups[case],row,tr).reset_index()
        allocations.append(shares.assign(seed=seed,stress_name=stress,case=case,source=tag))
    summary = summary.merge(metrics[['case']+GATES+['feasible_gate']],on='case',validate='one_to_one')
    summary['source'] = tag
    summary['rejection_fraction'] = summary.rejected_trade_count/summary.trade_count.replace(0,np.nan)
    summary['failed_gates'] = summary[GATES].apply(lambda r: ','.join(c for c in GATES if not r[c]),axis=1)
    return summary,checks,pd.concat(allocations,ignore_index=True),req


def make_pairs(summary):
    if summary.duplicated(KEY).any():
        raise ValueError('duplicated seed/scenario/case')
    a,b = [summary[summary.case.eq(case)].set_index(PAIR).sort_index() for case in (C9,C10)]
    if not a.index.equals(b.index) or not a.source.equals(b.source):
        raise ValueError('missing paired comparison')
    data = {'source':a.source,'C9_eligible':a.feasible_gate,'C10_eligible':b.feasible_gate,
            'both_eligible':a.feasible_gate & b.feasible_gate,'C9_failed':a.failed_gates,'C10_failed':b.failed_gates}
    for field in DELTA_FIELDS:
        data[field+'_c10_minus_c9'] = b[field]-a[field]
    for tag, df in [('C9',a),('C10',b)]:
        for col in ['trade_count','rejected_trade_count','rejection_fraction','planned_realized_trade_gap_kwh',
                    'fairness_jain','p2p_delivered_kwh']:
            data[tag+'_'+col] = df[col]
    return pd.DataFrame(data).reset_index()


def describe_pairs(paired):
    scopes = {'all_pairs':paired,'both_eligible':paired[paired.both_eligible],
              'one_or_both_failed':paired[~paired.both_eligible]}
    scopes.update({name: part for name, part in paired.groupby('stress_name')})
    results = []
    for name, df in scopes.items():
        if df.empty:
            continue
        row = dict(scope=name,pairs=len(df),both_eligible=int(df.both_eligible.sum()),
                   C9_eligible=int(df.C9_eligible.sum()),C10_eligible=int(df.C10_eligible.sum()))
        for tag in ['C9','C10']:
            n = int(df[tag+'_trade_count'].sum())
            rejected = int(df[tag+'_rejected_trade_count'].sum())
            row[tag+'_proposal_count'] = n
            row[tag+'_rejected_count'] = rejected
            row[tag+'_pooled_rejection_fraction'] = rejected/n if n else np.nan
            row[tag+'_mean_abs_gap_kwh'] = df[tag+'_planned_realized_trade_gap_kwh'].mean()
        for field in DELTA_FIELDS:
            x = df[field+'_c10_minus_c9']
            row['mean_delta_'+field] = x.mean()
            if field in ['fairness_jain','rejection_fraction']:
                row[field+'_defined_pairs'] = int(x.notna().sum())
        results.append(row)
    return pd.DataFrame(results)


def chart(table, filename):
    by = table.set_index('scope').loc[CFG['stress_scenarios']].sort_values('both_eligible',ascending=True,kind='stable')
    names = {'normal':'Normal','midday_cloud_drop':'Midday cloud cover',
             'arrival_burst':'Arrival burst','low_pv_high_ev':'Low PV, high EV demand',
             'forecast_error_congestion':'Forecast error, congestion',
             'ev_surge_low_pv':'EV surge, low PV','outage_forecast_error':'Outage, forecast error'}
    labels = [names[name] for name in by.index]
    fig,(left,right)=plt.subplots(ncols=2,sharey=True,figsize=(9.2,4.35),layout='constrained',
                                    gridspec_kw={'width_ratios':[1.4,1]})
    y = np.arange(len(labels))
    color = ['#10796b' if n==10 else '#767f93' for n in by.both_eligible]
    bars = left.barh(y, -by.mean_delta_planned_realized_trade_gap_kwh, color=color,height=.61)
    left.bar_label(bars,fmt='%.2f',padding=3,fontsize=8.4)
    left.margins(x=.18)
    left.set_yticks(y,labels,fontsize=9)
    left.set_xlabel('Mean reduction in two-sided gap (kWh)',fontsize=9)
    left.set_title('C9 gap − C10 gap',fontsize=10,loc='left',weight='bold')
    for tag,mark,offset,col in [('C9','o',-.11,'#355980'),('C10','s',.11,'#ac4c1a')]:
        right.scatter(100*by[tag+'_pooled_rejection_fraction'],y+offset,marker=mark,label=tag,color=col,s=25)
    right.set_xticks([0,25,50,75,100])
    right.set_xlim(-5,105)
    right.set_xlabel('Pooled rejection rate (%)',fontsize=9)
    right.set_title('Rejected proposals',fontsize=10,loc='left',weight='bold')
    right.legend(loc='upper center',ncol=2,frameon=False,fontsize=8.5)
    for ax in [left,right]:
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dce3ea',linewidth=.6)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
    fig.suptitle('10 matched three-day runs per condition  •  Green bars identify conditions passing all gates',
                 fontsize=10,weight='bold')
    fig.savefig(filename,dpi=280)
    plt.close(fig)


def archive_rows():
    rows,checks,shares,hashes=[],[],[],{}
    for seed in CFG['seeds']:
        for scenario in CFG['stress_scenarios']:
            row,check,allocation,files=check_pair(seed,scenario,revised=False)
            rows.append(row)
            checks.append(check)
            shares.append(allocation)
            hashes.update(files)
        print(f'Checked {seed} original case gates and matched schedules',flush=True)
    old=pd.concat(rows,ignore_index=True)
    path=ARCHIVE/'market_ablation_summary.csv'
    hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    expected=pd.read_csv(path).set_index(KEY).sort_index()
    computed=old.set_index(KEY).sort_index()[expected.columns]
    pd.testing.assert_frame_equal(computed,expected,check_dtype=False,rtol=0,atol=1e-8)
    old.to_csv(OUT/'archived_cases_verified.csv',index=False)
    pd.concat(checks).to_csv(OUT/'archived_schedule_checks.csv',index=False)
    pd.concat(shares).to_csv(OUT/'archived_deficit_shares.csv',index=False)
    desc=describe_pairs(make_pairs(old))
    desc.to_csv(OUT/'archived_scopes.csv',index=False)
    (OUT/'archived_input_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    return old


def market(historical_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    old=archive_rows()
    if historical_only:
        print(pd.read_csv(OUT/'archived_scopes.csv').iloc[:,:13].to_string(index=False))
        return
    checks=pd.read_csv(OUT/'archived_schedule_checks.csv')
    shares=pd.read_csv(OUT/'archived_deficit_shares.csv')
    def retained(frame):
        return frame[frame.stress_name.ne(AFFECTED)]
    frames, audits, amounts, hashes = [retained(old)],[retained(checks)],[retained(shares)],{}
    ledgers=[]
    for seed in CFG['seeds']:
        row,check,allocation,files=check_pair(seed,AFFECTED,revised=True)
        folders = [OUT/f'seed_{seed}',SOURCE/f'seed_{seed}'/AFFECTED]
        ledgers.append(verify_corrected_ledgers(folders).assign(seed=seed,stress_name=AFFECTED))
        frames.append(row)
        audits.append(check)
        amounts.append(allocation)
        hashes.update(files)
    current=pd.concat(frames,ignore_index=True).sort_values(KEY)
    paired=make_pairs(current)
    if len(paired)!=70 or current.source.eq('corrected_shared_plan').sum()!=20:
        raise ValueError('incorrect replacement scope')
    pd.concat(ledgers,ignore_index=True).to_csv(OUT/'corrected_settlement_checks.csv',index=False)
    current.to_csv(OUT/'market_ablation_summary.csv',index=False)
    paired.to_csv(OUT/'market_ablation_paired.csv',index=False)
    table=describe_pairs(paired)
    table.to_csv(OUT/'market_scopes.csv',index=False)
    pd.concat(audits).to_csv(OUT/'schedule_equivalence.csv',index=False)
    pd.concat(amounts).to_csv(OUT/'deficit_shares.csv',index=False)
    (OUT/'corrected_input_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    prev=old[old.stress_name.eq(AFFECTED)].set_index(KEY).sort_index()
    fixed=current[current.stress_name.eq(AFFECTED)].set_index(KEY).sort_index()
    difference=fixed[DELTA_FIELDS]-prev[DELTA_FIELDS]
    difference.to_csv(OUT/'change_from_archive_corrected_minus_original.csv')
    chart(table,OUT/'market_gap_and_rejections.png')
    print(table[['scope','pairs','both_eligible','mean_delta_planned_realized_trade_gap_kwh',
                 'mean_delta_p2p_delivered_kwh','mean_delta_fairness_jain','fairness_jain_defined_pairs',
                 'mean_delta_rejected_trade_count','mean_delta_rejection_fraction']].to_string(index=False))
    print('Largest absolute change after intervention correction',difference.abs().max().to_dict())
