"""Reprice authenticated original schedules. No controller is solved here."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from objective3.tsg_extension.risk_pareto import corrected_calendar, settings_from_config, _setting_id
from objective3.config import load_config
from objective3.tsg_extension.common import sha256_file

def main():
    source=ROOT/'results_tsg_extension/risk_pareto'
    output=ROOT/'results_targeted/risk'
    output.mkdir(parents=True,exist_ok=True)
    archived=pd.read_csv(source/'risk_pareto_summary.csv')
    settings=settings_from_config(load_config('tsg_extension/risk_pareto'))
    assert len(archived)==len(settings) and set(archived.setting_id)==set(map(_setting_id,settings))
    man=pd.read_csv(source.parent/'final/TSG_EXTENSION_MANIFEST.csv')
    hashes={str(r.path).replace(chr(92),'/').split('results_tsg_extension/')[-1]:r.sha256 for r in man.itertuples()}
    assert sha256_file(source/'risk_pareto_summary.csv')==hashes['risk_pareto/risk_pareto_summary.csv']
    rows=[]; series=[]
    for record in archived.to_dict('records'):
        case_id=record['setting_id']
        path=source/case_id/'novelty_case_interval_results.csv'
        sha=sha256_file(path)
        if sha!=hashes['risk_pareto/'+case_id+'/'+path.name]:
            raise ValueError('archive integrity check failed '+case_id)
        a=pd.read_csv(path,usecols=['timestamp','case','microgrid_id','grid_import_kwh','p2p_delivered_kwh','scenario_count'])
        assert len(a)==14400 and a.case.eq('C10_DC_JOINT_RISK_P2P').all()
        assert set(a.microgrid_id)==set('MG'+str(i) for i in range(1,6)) and not a.duplicated(['timestamp','microgrid_id']).any()
        assert set(a.scenario_count.dropna())-{0}=={record['scenario_count']}
        daily,report=corrected_calendar(a,float(record['grid_energy_cost']))
        # An independent calculation uses explicit offset timestamps and the local tariff.
        t=pd.to_datetime(a.timestamp)
        assert str(t.dt.tz)=='UTC-08:00'
        x=a.assign(date=t.dt.date,price=np.select([(t.dt.hour>=16)&(t.dt.hour<21),(t.dt.hour>=8)&(t.dt.hour<16)],[.28,.18],default=.12))
        x['dollars']=x.grid_import_kwh*x.price
        y=x.groupby('date').agg(interval_site_rows=('timestamp','size'),grid_kwh=('grid_import_kwh','sum'),cost_usd=('dollars','sum'))
        assert len(y)==30 and (y.interval_site_rows==480).all()
        assert len(pd.date_range(t.min(),t.max(),freq='15min'))==t.nunique()==2880
        np.testing.assert_allclose(y.cost_usd,daily,atol=1e-10,rtol=0)
        np.testing.assert_allclose([y.grid_kwh.sum(),x.p2p_delivered_kwh.sum(),x.groupby('timestamp').grid_import_kwh.sum().max()*4],
            [record['grid_import_kwh'],record['p2p_delivered_kwh'],record['peak_grid_kw']],atol=1e-8,rtol=0)
        y.insert(0,'setting_id',case_id)
        series.append(y.reset_index())
        rows.append({**record, **report, 'observations':len(a),'source_sha256':sha,
                     'reconciliation_error_usd':float(daily.sum()-record['grid_energy_cost'])})
    out=pd.DataFrame(rows)
    out.to_csv(output/'risk_pareto_summary.csv',index=False)
    pd.concat(series).to_csv(output/'daily_local.csv',index=False)
    cols=['setting_id','daily_cost_mean','daily_cost_p95','daily_cost_worst']
    comp=archived[cols].merge(out[cols],on='setting_id',suffixes=('_archived_utc','_local'))
    comp.to_csv(output/'risk_changes.csv',index=False)
    print(comp.to_string(index=False))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.9),sharey=True,layout='constrained',width_ratios=[1.35,1,1])
    opts=[('cvar_weight','CVaR weight'),('cvar_alpha','CVaR level'),('scenario_count','Scenarios')]
    ref=load_config('tsg_extension/risk_pareto')['reference']
    for ax,(key,caption) in zip(axes,opts):
        v=out[np.logical_and.reduce([out[k]==v for k,v in ref.items() if k!=key])].sort_values(key)
        ticks=np.arange(len(v))
        ax.grid(axis='y',alpha=.24)
        for field,label,marker,col in [('daily_cost_mean','Mean','o','#0b6271'),('daily_cost_p95','95th percentile','s','#c14a21')]:
            ax.plot(ticks,v[field],marker=marker,lw=2,c=col,label=label)
        ax.set_xticks(ticks,[f'{i:g}' for i in v[key]])
        ax.set_xlabel(caption)
    axes[0].set_ylabel('Daily grid cost (USD)')
    axes[0].legend(loc='center',frameon=False)
    fig.suptitle('C10 cost across 30 Pacific calendar days',fontsize=13)
    for ext in ['png','pdf']:fig.savefig(output/('risk_cost_local.'+ext),dpi=250)
    print('Verified',len(out),'settings. Max absolute total cost residual',out.reconciliation_error_usd.abs().max())
if __name__=='__main__':main()
