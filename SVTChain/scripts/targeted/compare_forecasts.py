"""Column-level comparison of the newly fitted stress reference seed with the archive."""
from pathlib import Path
from collections import defaultdict
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'results_transaction_authoritative/intermediate'
NEW=ROOT/'results_targeted/reference'
TOL=1e-8


def compare(a,b):
    size=35000
    data=defaultdict(lambda:dict(rows=0,changed=0,beyond_tolerance=0,max_abs=0.0))
    for x,y in zip(pd.read_csv(a,chunksize=size,low_memory=False,float_precision='round_trip'),
                   pd.read_csv(b,chunksize=size,low_memory=False,float_precision='round_trip'),strict=True):
        if x.shape!=y.shape or not x.columns.equals(y.columns):
            raise ValueError(f'{a.name} schema or record count differs')
        for col in x.columns:
            u,v=x[col],y[col]
            m=data[col]
            m['rows']+=len(u)
            valid=u.notna()&v.notna()
            changed=(u.ne(v)&valid)|(u.isna()!=v.isna())
            m['changed']+=int(changed.sum())
            if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
                m['kind']='numeric'
                if valid.any():
                    delta=(u[valid].astype(float)-v[valid].astype(float)).abs()
                    m['max_abs']=max(m['max_abs'],float(delta.max()))
                    m['beyond_tolerance']+=int((delta>TOL).sum())
                m['beyond_tolerance']+=int((u.isna()!=v.isna()).sum())
            else:
                m['kind']='text'
                m['beyond_tolerance']+=int(changed.sum())
    rows=[dict(file=a.name,column=c,**vals) for c,vals in data.items()]
    print(a.name,rows[0]['rows'],[(r['column'],r['beyond_tolerance'],r['max_abs']) for r in rows if r['beyond_tolerance']],flush=True)
    return rows


def main():
    current=sorted((NEW/'intermediate').glob('*.csv'))
    if len(current)!=20:
        raise ValueError('expected 20 experiment tables')
    records=[]
    for p in current:
        records.extend(compare(OLD/p.name,p))
    out=pd.DataFrame(records)
    out.to_csv(NEW/'forecast_comparison_by_column.csv',index=False)
    identifiers=['forecast_origin','target_timestamp','horizon_step','target','actual','microgrid_id','quantile']
    assert not out.loc[out.column.isin(identifiers),'beyond_tolerance'].any()
    print('All recorded target series and identifiers align at absolute tolerance',TOL)
    print('Columns with differences above tolerance',sum(out.beyond_tolerance>0))
    print('All prediction differences are reported, with no overwrite of original measurements.')


if __name__=='__main__':
    main()
