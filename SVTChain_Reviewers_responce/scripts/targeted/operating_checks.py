"""Independently check operating measurements and produce corrected reporting tables."""
import argparse
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/targeted')]
from replay_market import C9, C10, PLAN_FIELDS, PLAN_IDS, compare_plans, digest, save_gz
from objective3.tsg_extension.reporting import plot_ieee33_summary

OUT = ROOT / 'results_targeted/operating'
TX = ROOT / 'results_transaction_authoritative'
IV = TX / 'intermediate'
C4 = 'C4_PROPOSED'
C12 = 'C12_RISK_DIGITAL_TESTBED'
KEYS = ['case', 'timestamp']
GRID = KEYS + ['microgrid_id']
DT = 0.25


def verify(x, y, atol=1e-9):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('nonfinite operating value')
    np.testing.assert_allclose(x,y,atol=atol,rtol=0)
    return np.abs(x-y)


def sweep(load, cfg):
    """Balanced backward/forward sweep independent of the project's nodal solver.

    Rows are independent intervals, columns are non-slack buses in line order.
    Positive active load means consumption. The root voltage is 1 + 0j p.u.
    """
    branches = cfg['branches']
    if ([b['to_bus'] for b in branches] != cfg['buses'][1:] or
            [b['from_bus'] for b in branches] != cfg['buses'][:-1]):
        raise ValueError('sweep requires the five-site series feeder')
    base_v, base_kva = cfg['base_voltage_line_line_v'], cfg['base_power_kva']
    base_amp = base_kva*1000/(np.sqrt(3)*base_v)
    z = np.array([complex(b['r_ohm_per_km'], b['x_ohm_per_km'])*b['length_km'] for b in branches])
    zpu = z * base_kva*1000/base_v**2
    voltage = np.ones_like(load, dtype=complex)
    for k in range(30):
        current = np.cumsum(np.conj(load/base_kva/voltage)[:,::-1],axis=1)[:,::-1]
        v = 1-np.cumsum(zpu*current,axis=1)
        err = abs(v-voltage).max()
        voltage = v
        if err < 1e-14:
            break
    else:
        raise ValueError(f'nonconvergent forward/backward sweep, residual {err}')
    amp = abs(current)*base_amp
    loss = np.sum(3*z.real*amp**2,axis=1)*DT/1000
    slack = current[:,0].real*base_kva*DT
    residual = abs(slack-load.real.sum(axis=1)*DT-loss)
    vmin, vmax = np.minimum(1, abs(voltage).min(axis=1)), np.maximum(1, abs(voltage).max(axis=1))
    invalid = ((vmin<cfg['limits']['vmin_pu']) | (vmax>cfg['limits']['vmax_pu']) |
               (amp > [b['imax_a'] for b in branches]).any(axis=1))
    print(f'Sweep of {len(load)} states in {k+1} iterations, final change {err:.3g} p.u.')
    return dict(min_voltage_pu=vmin, max_voltage_pu=vmax, max_current_a=amp.max(axis=1),
                feeder_loss_kwh=loss, slack_kwh=slack, ac_residual_kwh=residual, failed_limits=invalid)


def network_check(raw, network, ledger, cfg):
    states = network[network.network_record_type.eq('interval_state')].set_index(KEYS,verify_integrity=True).sort_index()
    trades = network[network.network_record_type.eq('trade')].copy()
    if len(states)!=14400 or len(network)!=len(trades)+len(states) or not states[['base_converged','post_converged']].all().all():
        raise ValueError('unexpected coverage or convergence')
    buses = cfg['buses'][1:]
    def matrix(field):
        return raw[field].unstack('microgrid_id').loc[states.index,buses].to_numpy()
    def stored(field):
        return pd.DataFrame([json.loads(x) for x in states[field]])[buses].to_numpy()
    def allocations(column, qty):
        by = trades.groupby(KEYS+[column])[qty].sum().unstack(column)
        return by.reindex(index=states.index,columns=buses).fillna(0.0).to_numpy()
    ev, pv, local = [matrix(name)/DT for name in ('scheduled_kwh','pv_available_kwh','local_pv_used_kwh')]
    q = ev*np.tan(np.arccos(cfg['assumptions']['ev_power_factor_lagging']))
    verify(local, np.minimum(ev,pv))
    for x, field in [(pv,'pv_available_kw'),(ev,'scheduled_ev_kw'),(local,'local_pv_used_kw'),
                     (local-ev,'base_active_kw'),(-q,'base_reactive_kvar')]:
        verify(x, stored(field+'_json'))
    sold, received = allocations('seller_id','approved_sent_kwh'), allocations('buyer_id','received_kwh')
    grid, curtailed = (ev-local)*DT-received, (pv-local)*DT-sold
    if min(grid.min(),curtailed.min(),sold.min(),received.min()) < -1e-9:
        raise ValueError('negative operating quantity')
    for field, expected in [('p2p_sent_kwh',sold), ('p2p_delivered_kwh',received),
                            ('pv_curtailment_kwh',curtailed),('grid_import_kwh',grid)]:
        verify(matrix(field), expected)
    rec = pd.DataFrame(index=states.index)
    rec['max_site_balance_error_kwh'] = abs((pv-ev)*DT+matrix('grid_import_kwh')+received-sold-matrix('pv_curtailment_kwh')).max(axis=1)
    for name, injections in [('base',0),('post',sold/DT)]:
        # Buyer demand is already in EV load. P2P receipts replace grid billing only.
        computed = sweep(ev-local-injections+1j*q,cfg)
        for metric, values in computed.items():
            tag = name+'_'+metric
            rec[tag] = values
            if metric in ('slack_kwh','ac_residual_kwh','failed_limits'):
                continue
            original = tag
            if metric=='feeder_loss_kwh':
                original = ('base' if name=='base' else 'full_state')+'_total_i2r_loss_kwh'
            threshold = 1e-6 if metric=='max_current_a' else 1e-9
            rec[tag+'_error'] = verify(values, states[original], threshold)
    rec['trade_loss_kwh'] = trades.groupby(KEYS).loss_kwh.sum().reindex(rec.index,fill_value=0)
    rec['positive_increment_kwh'] = (rec.post_feeder_loss_kwh-rec.base_feeder_loss_kwh).clip(lower=0)
    rec['allocated_loss_error_kwh'] = verify(rec.positive_increment_kwh,rec.trade_loss_kwh,1e-8)
    verify((sold-received).sum(axis=1), rec.trade_loss_kwh)
    linked = trades.merge(ledger,on=KEYS+['trade_id','seller_id','buyer_id'],validate='one_to_one',how='outer',indicator=True)
    if not linked._merge.eq('both').all():
        raise ValueError('unlinked trade or settlement')
    for key in ['sent_mwh','received_mwh','loss_mwh']:
        if not pd.api.types.is_integer_dtype(linked[key].dtype):
            raise ValueError('settlement requires integer mWh')
    verify(linked.sent_mwh-linked.received_mwh,linked.loss_mwh,0)
    # Only C12 provides a separate integer residual column. Recompute it for
    # every case using the three mandatory integer token amounts.
    for key in ['buyer_payment_microcurrency','seller_credit_microcurrency','network_charge_microcurrency']:
        if not pd.api.types.is_integer_dtype(linked[key].dtype):
            raise ValueError('settlement requires integer microcurrency')
    verify(linked.buyer_payment_microcurrency-linked.seller_credit_microcurrency-linked.network_charge_microcurrency,0,0)
    verify(linked.settlement_residual,0,0)
    verify(linked.loc[linked.case.eq(C12),'settlement_residual_microcurrency'],0,0)
    verify(linked.sent_mwh*1e-6,linked.approved_sent_kwh,5.001e-7)
    verify(linked.received_mwh*1e-6,linked.received_kwh,5.001e-7)
    linked['loss_rounding_error_kwh'] = verify(linked.loss_kwh,linked.loss_mwh*1e-6,1.0001e-6)
    rec['ledger_loss_mWh'] = linked.groupby(KEYS).loss_mwh.sum().reindex(rec.index,fill_value=0)
    combined = {}
    for case, rows in rec.groupby(level='case'):
        result = dict(n_intervals=len(rows))
        for key in rows.columns:
            x = rows[key]
            if key.endswith(('_error','_error_kwh','_residual_kwh','_current_a','max_voltage_pu')):
                result['max_'+key] = x.max()
            elif key.endswith('min_voltage_pu'):
                result['min_'+key] = x.min()
            else:
                result[key] = x.sum()
        case_rows = linked[linked.case.eq(case)]
        result.update(n_trades=len(case_rows), max_trade_rounding_error_kwh=case_rows.loss_rounding_error_kwh.max(),
                      ledger_loss_kwh=rows.ledger_loss_mWh.sum()*1e-6,
                      signed_increment_kwh=rows.post_feeder_loss_kwh.sum()-rows.base_feeder_loss_kwh.sum())
        combined[case] = result
    table = pd.DataFrame.from_dict(combined,orient='index').rename_axis('case').reset_index()
    if table[['post_failed_limits','base_failed_limits']].to_numpy().sum()!=0:
        raise ValueError('nominal AC violations')
    verify(table.max_post_ac_residual_kwh,0,1e-10)
    verify(table.max_base_ac_residual_kwh,0,1e-10)
    return rec.reset_index(), table


def peaks(raw):
    rows, days = [], []
    for case, iv in raw.groupby(level='case'):
        slots = iv.grid_import_kwh.unstack('microgrid_id').droplevel('case') / DT
        stamps = pd.to_datetime(slots.index, utc=True).tz_convert('America/Los_Angeles')
        if (slots.shape != (2880,5) or slots.isna().any().any() or
            not stamps.equals(pd.date_range('2019-01-01',periods=2880,freq='15min',tz=stamps.tz))):
            raise ValueError('nominal schedule must include 30 complete local days')
        agg, site = slots.sum(axis=1), slots.max(axis=1)
        tariff = np.select([(stamps.hour>=16)&(stamps.hour<21),(stamps.hour>=8)&(stamps.hour<16)],[.28,.18],default=.12)
        rows.append(dict(case=case,grid_import_kwh=agg.sum()*DT,grid_energy_cost=(agg*tariff).sum()*DT,
                         peak_grid_kw=agg.max(),aggregate_peak_first=agg.idxmax(),single_site_peak_kw=site.max(),
                         site_peak_first=site.idxmax(),peak_site=slots.loc[site.idxmax()].idxmax(),
                         p2p_sent_kwh=iv.p2p_sent_kwh.sum(),p2p_delivered_kwh=iv.p2p_delivered_kwh.sum()))
        daily = pd.DataFrame(dict(coincident_kw=agg,single_site_kw=site))
        daily = daily.groupby(stamps.date).max().rename_axis('local_date').reset_index().assign(case=case)
        days.append(daily)
    return pd.DataFrame(rows).set_index('case'),pd.concat(days,ignore_index=True)


def peak_figure(summary, path):
    names, colors = ['C4','C10'], ['#325a86','#087a6b']
    view = summary.loc[[C4,C10]]
    fig, ax = plt.subplots(figsize=(6.4,3.3), layout='constrained')
    x = np.arange(2)
    for i, record in enumerate(view.itertuples()):
        bars = ax.bar(x+(i-.5)*.31,[record.peak_grid_kw,record.single_site_peak_kw],width=.3,
                      color=colors[i],label=names[i])
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.set_xticks(x,['Coincident sum across five sites','Largest individual site'])
    ax.spines[['right','top']].set_visible(False)
    ax.set_ylim(0,24)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e7e9ec')
    ax.set_ylabel('Peak grid import (kW)')
    ax.legend(ncol=2,frameon=False)
    ax.set_title('30-day nominal run  •  15-minute averages',loc='left',fontsize=11,fontweight='bold')
    fig.savefig(path,dpi=280)
    plt.close(fig)


def nominal():
    out = OUT/'nominal'
    out.mkdir(exist_ok=True, parents=True)
    paths = [ROOT/'results/intermediate/case_interval_results.csv', IV/'novelty_case_interval_results.csv',
             IV/'novelty_network_validated_trades.csv',IV/'novelty_settlement.csv', ROOT/'configs/network.yaml',
             TX/'tables/Table_N06_C1_C4_C8_C12_case_comparison.csv', OUT/'previous_c4_verification.log']
    basic = GRID+['grid_import_kwh','p2p_sent_kwh','p2p_delivered_kwh','pv_curtailment_kwh']
    baseline = pd.read_csv(paths[0], usecols=basic)
    baseline = baseline.loc[baseline.case.eq(C4)]
    new = pd.read_csv(paths[1], usecols=basic+PLAN_FIELDS+PLAN_IDS, low_memory=False)
    audit = compare_plans(new[new.case.eq(C9)],new[new.case.eq(C10)])
    # C12 is a digital-execution case. Verify physical and plan fields directly,
    # and report any differences in auxiliary forecast fields independently.
    a,b = [new[new.case.eq(name)].set_index(['timestamp','microgrid_id']).sort_index() for name in [C12,C10]]
    if not a.index.equals(b.index):
        raise ValueError('unmatched digital slots')
    aux = []
    for key in PLAN_FIELDS+basic[3:]:
        delta = abs(a[key]-b[key])
        if key not in ['role_confidence','buy_probability','sell_probability','conservative_sell_kwh','conservative_buy_kwh']:
            verify(a[key],b[key])
        aux.append(dict(comparison='C12 versus C10',field=key,n=len(delta),max_abs_error=delta.max(),
                        changed_rows_gt_1e_minus_9=int(delta.gt(1e-9).sum()),
                        changed_rows_positive_demand=int((delta.gt(1e-9)&a.requested_active_kwh.gt(1e-9)).sum())))
    pd.concat([audit,pd.DataFrame(aux)]).to_csv(out/'schedule_equivalence.csv',index=False)
    raw = pd.concat([baseline, new[basic]]).set_index(GRID,verify_integrity=True).sort_index()
    summary, days = peaks(raw)
    original = pd.read_csv(paths[5]).set_index('case').loc[summary.index]
    for field in ['grid_import_kwh','grid_energy_cost','peak_grid_kw','p2p_sent_kwh','p2p_delivered_kwh']:
        verify(summary[field], original[field])
    log = paths[6].read_text()
    for key, name in [('peak_grid_kw','aggregate'),('single_site_peak_kw','single')]:
        verify(summary.at[C4,key], float(re.search(r'C4 peak '+name+r' ([\d.]+)',log).group(1)))
    summary.to_csv(out/'nominal_peaks_and_grid.csv')
    days.to_csv(out/'daily_peaks.csv',index=False)
    peak_figure(summary,out/'nominal_peaks.png')
    print(summary.to_string())
    detail, table = network_check(new.set_index(GRID,verify_integrity=True),pd.read_csv(paths[2],low_memory=False),
                                  pd.read_csv(paths[3], low_memory=False),json.loads(paths[4].read_text()))
    detail_cols = ['case','base_feeder_loss_kwh','post_feeder_loss_kwh','positive_increment_kwh','ledger_loss_kwh']
    print(table[detail_cols].to_string(index=False))
    verify(table.post_feeder_loss_kwh,original.loc[table.case,'full_state_i2r_loss_kwh'],1e-8)
    verify(table.trade_loss_kwh,original.loc[table.case,'i2r_loss_kwh'])
    table.to_csv(out/'ac_and_settlement.csv',index=False)
    save_gz(detail,out/'independent_sweep.csv.gz')
    info = dict(verified_cases=list(summary.index), source_hashes={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
                earlier_log='Historical pinned C4 check. Raw C4 operating rows used directly for new calculations.',
                ac_method='Backward and forward radial sweep on the balanced five-site feeder',
                voltage_current_states=len(detail)*2, trade_ledger_links=int(table.n_trades.sum()),
                maximum_voltage_error=float(detail.filter(regex='voltage_pu_error$').to_numpy().max()),
                maximum_current_error_a=float(detail.filter(regex='current_a_error$').to_numpy().max()),
                maximum_ac_balance_residual_kwh=float(detail.filter(regex='ac_residual_kwh$').to_numpy().max()),
                aggregate_peak_reduction_pct=100*(1-summary.at[C10,'peak_grid_kw']/summary.at[C4,'peak_grid_kw']),
                grid_cost_change_pct=100*(summary.at[C10,'grid_energy_cost']/summary.at[C4,'grid_energy_cost']-1))
    (out/'validation.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))


def ieee33():
    folder = OUT/'ieee33'
    data = pd.read_csv(folder/'ieee33_summary.csv')
    if data.intervals.sum()!=5184 or not data.intervals.eq(288).all():
        raise ValueError('incomplete 72-hour summary')
    plot_ieee33_summary(data,folder/'ieee33_summary.png')
    print('Verified duration and exported IEEE 33-bus plot')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part', choices=['all','nominal','market','ieee33','historical_market'],default='all')
    part = p.parse_args().part
    if part in ('all','nominal'):
        nominal()
    if part in ('all','ieee33'):
        ieee33()
    if part in ('all','market','historical_market'):
        from market_checks import market
        market(historical_only=part=='historical_market')
