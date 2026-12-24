"""Recover the normal-only 30 matched days and test sensitivity to the choice of pairing unit."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
TABLES=ROOT/'results_transaction_authoritative/tables'
OUT=ROOT/'results_targeted/statistics'
METRICS=['grid_import_kwh','grid_energy_cost','curtailment_kwh','p2p_delivered_kwh','peak_grid_kw','pv_utilization']
CASES=['C4_PROPOSED','C10_DC_JOINT_RISK_P2P']


def verify():
    matched=pd.read_csv(OUT/'normal_matched_days.csv')
    daily=pd.read_csv(OUT/'normal_daily_units.csv')
    original=pd.read_csv(TABLES/'Table_N11_paired_statistics.csv')
    pd.testing.assert_frame_equal(matched,original,check_exact=False,atol=2e-10,rtol=1e-10)
    assert len(matched)==8 and matched.matched_units.eq(30).all()
    assert len(daily)==60 and daily.scenario_id.str.contains('__stress_normal__3d').all()
    assert daily.case_feasible_gate.all() and set(daily.case)==set(CASES)
    assert daily.groupby(['case','seed']).matched_day.nunique().eq(3).all()
    assert set(daily.seed)==set(range(20260812,20260822))
    np.testing.assert_allclose(multipletests(matched.wilcoxon_p,method='holm')[1],matched.holm_adjusted_p,
                               atol=1e-12,rtol=0)
    source=pd.read_csv(TABLES/'Table_N10_risk_stress_summary.csv')
    normal=source.loc[(source.stress_name=='normal')&source.feasible_gate].copy()
    assert len(normal)==20 and not normal.duplicated(['seed','case']).any()
    for case in CASES:
        g=daily[daily.case==case].groupby('seed')
        target=normal[normal.case==case].set_index('seed').sort_index()
        np.testing.assert_array_equal(g.size().index,target.index)
        for m in METRICS:
            if m=='peak_grid_kw':
                observed=g[m].max()
            elif m=='pv_utilization':
                observed=g.pv_used_kwh.sum()/g.pv_available_kwh.sum()
            else:
                observed=g[m].sum()
            np.testing.assert_allclose(observed,target[m],atol=1e-8,rtol=0,err_msg=m)
    a,b=[normal[normal.case==c].set_index('seed')[METRICS].sort_index() for c in CASES]
    diff=b-a
    report=pd.DataFrame({'delta_mean':diff.mean(),'delta_median':diff.median(),
                         'positive':(diff>1e-9).sum(),'negative':(diff< -1e-9).sum(),
                         'near_zero':(abs(diff)<=1e-9).sum()})
    for key,values in [('raw',diff),('zeroed',diff.mask(abs(diff)<=1e-9,0.))]:
        p=values.apply(lambda col:wilcoxon(col,alternative='two-sided',method='auto').pvalue
                       if col.ne(0.).any() else 1.)
        report[key+'_p_two_sided']=p
        report[key+'_holm_6']=multipletests(p,method='holm')[1]
    report.index.name='metric'
    report.to_csv(OUT/'seed_sensitivity.csv')
    diff.to_csv(OUT/'normal_seed_deltas.csv')
    print('N11 reproduced from 60 normal controller-days. All 20 three-day totals match N10.')
    print(matched[['metric','paired_difference_mean_b_minus_a','holm_adjusted_p']].to_string(index=False))
    print('Three-day seed pairs with six varying endpoints. Display and zeroing threshold = 1e-9.')
    print(report.to_string())
    fig,axes=plt.subplots(1,2,figsize=(8.8,4.1),layout='constrained',sharey=True)
    for ax,m,label in zip(axes,['peak_grid_kw','grid_energy_cost'],['Peak grid import (kW)','Grid energy cost (USD)']):
        d=diff[m].to_numpy()
        ix=np.arange(1,len(d)+1)
        ax.axvline(0,color='#657578',lw=1.1)
        ax.hlines(ix,0,d,lw=2,color='#448088')
        ax.scatter(d,ix,color='#073b4c',s=26,zorder=4)
        ax.axvline(d.mean(),color='#bb5031',lw=1.45,ls='--',label='Mean difference')
        ax.set_xlabel(label)
        ax.set_yticks(ix,[str(x) for x in diff.index])
        ax.grid(axis='x',alpha=.15)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_ylim(.3,10.7)
        ax.set_title(f"Holm p = {report.loc[m,'raw_holm_6']:.3f}",fontsize=10)
    axes[0].set_ylabel('Scenario seed')
    fig.suptitle('C10 minus C4 over three normal days per seed\nDashed lines show the mean differences',fontsize=12)
    for ext in ('png','pdf'):
        fig.savefig(OUT/('normal_seed_contrasts.'+ext),dpi=240,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    verify()
