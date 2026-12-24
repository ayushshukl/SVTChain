"""Replay only the C9 market and AC screen on a corrected forecast/congestion scheduler run."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from objective3.evaluation.metrics import summarize_case
from objective3.experiments import MatchedCaseRunConfig, _apply_p2p_and_network
from objective3.evaluation.stress import standard_stress_scenarios
from objective3.tsg_extension.market_ablation import BASELINE

CFG = json.loads((ROOT / 'configs/tsg_extension/market_ablation.yaml').read_text())
C9, C10 = CFG['cases']
AFFECTED = 'forecast_error_congestion'
SOURCE = ROOT / 'results_targeted/stress'
OUT = ROOT / 'results_targeted/operating/market'
PLAN_FIELDS = [
    'scheduled_kwh', 'pv_available_kwh', 'local_pv_used_kwh', 'pretrade_surplus_kwh',
    'pretrade_deficit_kwh', 'planned_buy_kwh', 'planned_sell_kwh', 'planned_grid_kwh',
    'planned_pv_used_kwh', 'requested_active_kwh', 'buyer_urgency', 'role_confidence',
    'buy_probability', 'sell_probability', 'conservative_sell_kwh', 'conservative_buy_kwh',
]
PLAN_IDS = ['joint_scenario_sha256', 'scenario_fingerprint_sha256', 'optimizer_status']
INDEX = ['timestamp', 'microgrid_id']


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def compare_plans(first, second, *, comparison='C9 versus C10', tolerance=1e-10):
    """Check complete matched keys, pre-market state and scenario identity."""
    a, b = [x.set_index(INDEX, verify_integrity=True).sort_index() for x in [first, second]]
    if not a.index.equals(b.index) or a.empty:
        raise ValueError('mismatched schedule keys')
    rows = []
    for key in PLAN_FIELDS:
        x, y = [frame[key].to_numpy(dtype=float) for frame in (a,b)]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'missing or non-finite in {key}')
        delta = abs(x - y).max()
        if delta > tolerance:
            raise ValueError(f'{comparison} changed {key} by {delta}')
        rows.append(dict(comparison=comparison, field=key, n=len(x), max_abs_error=delta))
    for key in PLAN_IDS:
        missing = a[key].isna()
        if key == 'joint_scenario_sha256':
            missing &= ~a['optimizer_status'].eq('baseline')
        if missing.any() or not a[key].equals(b[key]):
            raise ValueError(f'{comparison} mismatched {key}')
        rows.append(dict(comparison=comparison, field=key, n=len(a), max_abs_error=0.0))
    return pd.DataFrame(rows)


def save_gz(frame, path):
    frame.to_csv(path, index=False, compression=dict(method='gzip', compresslevel=4, mtime=0))


def read_time(path):
    df = pd.read_csv(path, low_memory=False, float_precision='round_trip')
    df['timestamp'] = pd.to_datetime(df.timestamp, utc=True).dt.tz_convert('America/Los_Angeles')
    return df


def replay(seed):
    src = SOURCE / f'seed_{seed}' / AFFECTED
    out = OUT / f'seed_{seed}'
    out.mkdir(exist_ok=True, parents=True)
    metadata = json.loads((src / 'metadata.json').read_text())
    if (metadata['seed'],metadata['stress_name'],metadata['days']) != (seed,AFFECTED,3):
        raise ValueError('unexpected source scenario')
    for key, expected in metadata['artifacts'].items():
        if digest(src / key) != expected:
            raise ValueError(f'corrupt C10 trace {key}')
    scenario = next(x for x in standard_stress_scenarios() if x.name == AFFECTED)
    cfg = MatchedCaseRunConfig(**metadata['applied'])
    if cfg != BASELINE._matched_case_run_config(scenario):
        raise ValueError('unmatched intervention')
    pre = read_time(src / 'pre_market.csv.gz')
    c10 = read_time(src / 'case_interval_results.csv.gz')
    if len(pre) != 5 * 96 * 3 or not pre.case.eq(C10).all() or not c10.case.eq(C10).all():
        raise ValueError('unexpected source schedule')
    check = compare_plans(pre, c10, comparison='premarket versus C10')
    pre['case'] = C9
    # Timing a shared LP as two independent runs would misstate the cost.
    pre.drop(columns=['optimizer_runtime_ms'], inplace=True, errors='ignore')
    post, network, settlement = _apply_p2p_and_network(
        pre, C9, True, 15, use_fairness=True, run_config=cfg, trade_cap_mode='physical', risk_pricing=False,
    )
    check = pd.concat([check, compare_plans(post,c10)], ignore_index=True)
    sess = pd.read_csv(src / 'case_session_results.csv.gz', float_precision='round_trip')
    if not sess.case.eq(C10).all():
        raise ValueError('invalid session source')
    sess['case'] = C9
    runtime = pd.DataFrame({'optimizer_runtime_ms': [np.nan], 'full_loop_runtime_ms':[np.nan]})
    result = summarize_case(C9, post, sess, runtime, settlement, network)
    result = {k:v for k,v in result.items() if 'runtime' not in k}
    c10m = pd.read_csv(src / 'case_metrics.csv').iloc[0]
    for key in ['requested_kwh','served_kwh','unmet_kwh','reliability','deadline_completion_rate']:
        np.testing.assert_allclose(result[key], c10m[key], atol=1e-10, rtol=0)
    fp = metadata['current_stressed_input_sha256']
    if not post.scenario_fingerprint_sha256.eq(fp).all():
        raise ValueError('scenario fingerprint mismatch')
    for df in (network,settlement):
        df['seed'] = seed
        df['scenario_fingerprint_sha256'] = fp
    result.update(seed=seed, stress_name=AFFECTED, scenario_fingerprint_sha256=fp)
    for key, value in cfg.as_dict().items():
        result[key] = json.dumps(value) if isinstance(value,list) else value
    outputs = ['case_interval_results.csv.gz','network_validated_trades.csv.gz','settlement.csv.gz',
               'case_metrics.csv','schedule_equivalence.csv']
    for df, field in zip((post,network,settlement), outputs):
        save_gz(df, out / field)
    pd.DataFrame([result]).to_csv(out / outputs[3], index=False)
    check.to_csv(out / outputs[4], index=False)
    info = dict(schema='svt.c9-marketreplay.v1', seed=seed, condition=AFFECTED, days=3, source=src.relative_to(ROOT).as_posix(),
                source_metadata_sha256=digest(src / 'metadata.json'), matched_config=cfg.as_dict(),
                method='Shared C10 pre-market MPC schedule and EV sessions. Fresh C9 physical-cap pricing, matching, AC and settlement. No duplicated LP timing.',
                outputs={key:digest(out / key) for key in outputs})
    (out / 'metadata.json').write_text(json.dumps(info, indent=2)+'\n')
    print(f"seed={seed} grid_kWh={result['grid_import_kwh']:.9f} gate={result['feasible_gate']} "
          f"schedule_rows={len(pre)} max_delta={check.max_abs_error.max()}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, nargs='+', choices=CFG['seeds'], default=CFG['seeds'])
    for value in ap.parse_args().seed:
        replay(value)
