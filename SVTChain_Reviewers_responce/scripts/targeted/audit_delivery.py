"""Recompute delivery, meter and audit diagnostics from archived rows, offline.

Use the existing records only. No simulated events or live transactions are sent.
Run from any directory with python scripts/targeted/audit_delivery.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
KEY = ('condition', 'trial', 'trade_id')
MONEY = ('seller_credit_microcurrency', 'network_charge_microcurrency', 'buyer_payment_microcurrency')
ENERGY = ('sent_mwh', 'received_mwh', 'loss_mwh')
MILLION = 1_000_000


def check(test, reason):
    if not test:
        raise ValueError(reason)


def truth(value):
    check(value in ('True', 'False'), f'Expected Boolean, got {value!r}')
    return value == 'True'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def index(rows, *cols):
    ans = {}
    for row in rows:
        key = tuple(row[c] for c in cols)
        check(key not in ans, f'Duplicate row {key}')
        ans[key] = row
    return ans


def save(directory, name, rows, fields=None):
    with (directory / (name + '.csv')).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def charge(energy_mwh, rate):
    """Rounded once for each leg, with exact integer arithmetic."""
    check(energy_mwh >= 0 and rate >= 0, 'Invalid negative input')
    return (energy_mwh * rate + MILLION // 2) // MILLION


def legs(energy_mwh, trade):
    a = charge(energy_mwh, int(trade['energy_price_microcurrency_per_kwh']))
    b = charge(energy_mwh, int(trade['network_charge_microcurrency_per_kwh']))
    return a, b, a+b


def upper95(values):
    """Use the same order statistic as the fault campaign, numpy method='higher'."""
    return sorted(values)[math.ceil(0.95 * (len(values)-1))] if values else None


def sha(data):
    return hashlib.sha256(data).digest()


def canonical(obj):
    # Archived trial payloads have only ASCII keys and strings, integers and bools.
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def verify_trial(records, expected_root):
    """Rebuild a domain-separated binary tree and check each path against the stored root."""
    check(len(records) > 0, 'Empty proof trial')
    levels = [[sha(b'\0'+canonical(row)) for row in records]]
    while len(levels[-1]) > 1:
        nodes = levels[-1]
        pairs = nodes + nodes[-1:] if len(nodes) % 2 else nodes
        levels.append([sha(b'\1'+left+right) for left, right in zip(pairs[::2], pairs[1::2])])
    check(levels[-1][0].hex() == expected_root, 'Trial root mismatch')
    for position, leaf in enumerate(levels[0]):
        for level in levels[:-1]:
            neighbor = position ^ 1
            sibling = level[neighbor] if neighbor < len(level) else level[position]
            leaf = sha(b'\1' + (sibling+leaf if position % 2 else leaf+sibling))
            position //= 2
        check(leaf.hex() == expected_root, 'Trial inclusion failed')
    return len(records)


def audit_trial_roots(path, data, kind, config):
    ref = index(read(path), 'condition', 'trial')
    expected = {(condition, str(n)) for condition in config[kind+'_conditions']
                for n in range(config['trials_per_condition'])}
    check(expected == set(ref) == set(data), 'Trial list mismatch')
    result = []
    for key, rows in data.items():
        record = ref[key]
        count = verify_trial(rows, record['merkle_root_sha256'])
        check(count == int(record['record_count']) == int(record['proofs_verified']) ==
              config['trades_per_trial'], f'Trial count mismatch {key}')
        result.append(dict(group=kind, condition=key[0], trial=key[1],
                           root_sha256=record['merkle_root_sha256'], verified_paths=count,
                           archived_mutation_detected=truth(record['tamper_control_detected'])))
    return result


def scaled(value, rounding=ROUND_HALF_UP):
    return int((Decimal(str(value)) * MILLION).to_integral_value(rounding=rounding))


def audit_ledger(directory, inputs, plans):
    trades = index(read(inputs / 'novelty_settlement.csv'), 'trade_id')
    totals = defaultdict(lambda: defaultdict(int))
    seen = set()
    by_case = defaultdict(dict)
    for r in read(inputs / 'novelty_network_validated_trades.csv'):
        case = r['case'].split('_')[0]
        if r['network_record_type'] != 'trade':
            continue
        key = r['trade_id']
        check(key not in seen, f'Duplicate network row {key}')
        seen.add(key)
        t = trades[key,]
        check(all(r[f] == t[f] for f in ('case','timestamp','buyer_id','seller_id')), key)
        sent, received, loss = (int(t[c]) for c in ENERGY)
        check(sent == received + loss and min(sent, received, loss) >= 0, key)
        proposed, approved = int(t['proposed_mwh']), int(t['network_approved_mwh'])
        check(proposed == scaled(r['proposed_kwh']) and approved == scaled(r['approved_sent_kwh']), key)
        check(approved <= proposed + 1 and sent <= approved + 1, key)
        check(int(t['energy_price_microcurrency_per_kwh']) == scaled(r['unit_energy_price']), key)
        check(Decimal(t['settlement_residual']) == 0, key)
        if t['settlement_residual_microcurrency']:
            check(Decimal(t['settlement_residual_microcurrency']) == 0, key)
        check(tuple(int(t[c]) for c in MONEY) == legs(received, t), f'Payments {key}')
        if case == 'C12':
            plan = plans[t['plan_interval_id'],]
            check(r['plan_interval_id'] == t['plan_interval_id'] and
                  datetime.fromisoformat(t['timestamp']) == datetime.fromisoformat(plan['plan_timestamp']),
                  f'Plan link {key}')
        # C8-C11 used decimal half-up. C12 used Python round on a scaled float.
        for physical, recorded in [('approved_sent_kwh', sent), ('received_kwh', received)]:
            val = r[physical]
            expected = (round(float(val)*MILLION) if case == 'C12' else
                        scaled(val))
            check(expected == recorded, f'Rounding {key}, {physical}')
        check(abs(Decimal(r['loss_kwh'])*MILLION - loss) < 1, f'Loss linkage {key}')
        totals[case]['trades'] += 1
        for c in ENERGY + MONEY:
            totals[case][c] += int(t[c])
        if case in ('C10','C12'):
            by_case[case][key.split('-', 1)[1]] = (t, r['approved_sent_kwh'], r['received_kwh'])
    check(len(seen) == len(trades), 'Unlinked settlement rows')
    check(set(totals) == {'C8','C9','C10','C11','C12'}, 'Unexpected case set')
    save(directory, 'ledger_by_case', [dict(case=c, **totals[c]) for c in sorted(totals, key=lambda c:int(c[1:]))])
    check(by_case['C10'].keys() == by_case['C12'].keys(), 'C10 and C12 trade IDs differ')
    diffs = []
    for key, (a, x, y) in by_case['C10'].items():
        b, sx, sy = by_case['C12'][key]
        check(all(a[c] == b[c] for c in ('buyer_id','seller_id','timestamp')), key)
        check(max(abs(float(x)-float(sx)),abs(float(y)-float(sy))) < 1e-12, key)
        if any(a[c] != b[c] for c in ENERGY + MONEY):
            diffs.append(dict(common_trade_suffix=key, c10_sent_kwh=x, c12_sent_kwh=sx,
                              c10_received_kwh=y, c12_received_kwh=sy,
                              **{c+'_c12_minus_c10':int(b[c])-int(a[c]) for c in ENERGY+MONEY}))
    fields = ['common_trade_suffix','c10_sent_kwh','c12_sent_kwh','c10_received_kwh',
              'c12_received_kwh']+[c+'_c12_minus_c10' for c in ENERGY+MONEY]
    save(directory, 'c12_rounding_differences', diffs, fields)
    return trades, len(diffs)


def meter_reason(row, trade, model):
    """Diagnose the first blocking rule using simulated reference readings."""
    s, r, d = map(int,(row['observed_sent_mwh'],row['observed_received_mwh'],row['redundant_received_mwh']))
    st, rt = int(trade['sent_mwh']), int(trade['received_mwh'])
    check((int(row['true_sent_mwh']),int(row['true_received_mwh']))==(st,rt), 'Reference reading mismatch')
    def band(value):
        return max(model['energy_tolerance_floor_mwh'],round(value*model['energy_tolerance_ppm']/MILLION))
    a, b = band(st), band(rt)
    check((a,b)==(int(row['sent_tolerance_mwh']),int(row['received_tolerance_mwh'])), 'Tolerance mismatch')
    if min(s,r) < 0:
        return 'missing_observation'
    if abs(s-st)>a or abs(r-rt)>b:
        return 'energy_tolerance'
    if r>s:
        return 'received_exceeds_sent'
    if d>=0 and abs(d-r)>b:
        return 'conflicting_observations'
    if abs(int(row['timestamp_skew_seconds']))>model['timestamp_tolerance_seconds']:
        return 'timestamp_skew'
    if s>int(trade['network_approved_mwh'])+1:
        return 'approval_cap_plus_1_mwh'
    return 'settled'


def meter_audit(raw, ledger, config, out):
    readings = index(read(raw/'meter_trials.csv'), *KEY)
    groups = defaultdict(list)
    payloads = defaultdict(list)
    for (cond, trial, trade_id), r in readings.items():
        t = ledger[trade_id,]
        check(t['case']==config['source_case'], trade_id)
        reason = meter_reason(r,t,config['meter_model'])
        ok = reason=='settled'
        check(ok == (r['policy_outcome']=='settled_within_tolerance'), f'Meter outcome {trade_id}')
        ideal = int(t['buyer_payment_microcurrency'])
        check(ideal == int(r['ideal_buyer_payment_microcurrency']), trade_id)
        observed = int(r['observed_received_mwh'])
        simulated = legs(observed,t)[-1] if observed>=0 else None
        error = (simulated-ideal) if ok else None
        check(int(r['actual_buyer_payment_microcurrency']) == (simulated if ok else -1), trade_id)
        check((error or 0)==int(r['settlement_error_microcurrency']),trade_id)
        check(int(r['settlement_residual_microcurrency']) == 0, trade_id)
        naive_error = simulated - ideal if simulated is not None else 0
        check(int(r['unprotected_settlement_error_microcurrency']) == naive_error, trade_id)
        check(not truth(r['false_accept_outside_tolerance']), trade_id)
        if reason == 'approval_cap_plus_1_mwh':
            check(r['policy_reason'] == 'core_reconciliation_rejection:ValueError', trade_id)
        check(truth(r['audit_proof_verified']),trade_id)
        # A missing observation has no counterfactual amount. Keep the cell empty.
        groups[cond].append(dict(condition=cond,trial=trial,trade_id=trade_id,
                                 exposed=truth(r['fault_exposed']), outcome=reason,
                                 reference_received_mwh=int(t['received_mwh']),
                                 accepted_error_microcurrency=error,
                                 counterfactual_error_microcurrency=None if simulated is None else simulated-ideal))
        payloads[cond,trial].append(dict(
            schema_version='objective3.reviewer-revision-meter-audit.v1',condition=cond,
            trial=int(trial),trade_id=trade_id,fault_exposed=truth(r['fault_exposed']),
            policy_outcome=r['policy_outcome'], policy_reason=r['policy_reason'],
            **{k:int(r[k]) for k in ('true_sent_mwh','true_received_mwh','observed_sent_mwh',
                                      'observed_received_mwh','settlement_error_microcurrency',
                                      'settlement_residual_microcurrency')}))
    roots = audit_trial_roots(raw/'meter_audit_roots.csv',payloads,'meter',config)
    save(out,'meter_decisions',[r for cohort in groups.values() for r in cohort])
    summary = []
    original = index(read(raw/'meter_summary.csv'),'condition')
    for cond,cohort in groups.items():
        for label,select in [('all',cohort), ('exposed',[r for r in cohort if r['exposed']]),
                             ('clean',[r for r in cohort if not r['exposed']])]:
            errors = [r['accepted_error_microcurrency'] for r in select if r['outcome']=='settled']
            amounts = list(map(abs,errors))
            rejected = [r for r in select if r['outcome']!='settled']
            summary.append(dict(condition=cond, subset=label, attempts=len(select),settled=len(errors),
                                rejected=len(rejected),acceptance_pct=100*len(errors)/len(select) if select else None,
                                tolerance_rejections=sum(r['outcome']=='energy_tolerance' for r in rejected),
                                cap_rejections=sum(r['outcome']=='approval_cap_plus_1_mwh' for r in rejected),
                                mae_microcurrency=mean(amounts) if errors else None,
                                signed_mean_microcurrency=mean(errors) if errors else None,
                                p95_absolute_microcurrency=upper95(amounts),
                                max_absolute_microcurrency=max(amounts,default=None),
                                refused_reference_mwh=sum(r['reference_received_mwh'] for r in rejected)))
            if label=='all':
                old=original[cond,]
                check(len(errors)==int(old['settled_records']) and math.isclose(
                    mean(amounts),float(old['mean_absolute_settlement_error_microcurrency'])),cond)
    save(out,'meter_denominators',summary)
    return roots, summary


def fault_audit(raw,ledger,config,out):
    by_trade = defaultdict(list)
    events_by_id = index(read(raw/'iot_fault_events.csv'), 'condition', 'trial', 'event_id')
    for row in events_by_id.values():
        received = truth(row['delivered_to_gateway'])
        accepted = truth(row['gateway_accepted'])
        check(received == bool(row['arrival_ms']), row['event_id'])
        check(accepted == (row['gateway_reason'] == 'accepted'), row['event_id'])
        check(not accepted or received, row['event_id'])
        if received:
            elapsed = float(row['arrival_ms']) - int(row['publish_ms'])
            check(truth(row['published']) and elapsed == float(row['virtual_latency_ms']) >= 0,
                  row['event_id'])
        by_trade[tuple(row[k] for k in KEY)].append(row)
    tx=index(read(raw/'iot_fault_transactions.csv'),*KEY)
    check(by_trade.keys()==tx.keys(), 'Unmatched events and transactions')
    payloads=defaultdict(list)
    groups=defaultdict(list)
    horizon=config['transport_model']['completion_deadline_ms']
    for (cond,trial,key), row in tx.items():
        events=by_trade[cond,trial,key]
        primary=[e for e in events if e['event_kind']=='primary']
        accepted=[e for e in events if truth(e['gateway_accepted'])]
        check(sorted(e['direction'] for e in primary)==['received','sent'],key)
        check(len({e['direction'] for e in accepted})==len(accepted), key)
        complete={e['direction'] for e in accepted}=={'received','sent'}
        recovered=complete and any(e['event_kind']=='recovery_retry' for e in accepted)
        retries=sum(e['event_kind']=='recovery_retry' for e in events)
        for direction in ('sent', 'received'):
            attempts = [e for e in events if e['direction'] == direction]
            check(sum(e['event_kind'] == 'recovery_retry' for e in attempts)
                  <= config['transport_model']['maximum_retries'], key)
        start=min(int(e['publish_ms']) for e in primary)
        latency=max(int(float(e['arrival_ms'])) for e in accepted)-start if complete else -1
        on_time=complete and latency<=horizon
        check((complete, on_time, recovered, complete and not recovered) == tuple(
            truth(row[k]) for k in ('eventually_completed','within_deadline',
                                    'recovered_after_fault','primary_completed')),key)
        check(int(row['retry_messages'])==retries,key)
        check(not complete or latency==int(row['completion_latency_ms']), key)
        check(not complete or (truth(row['energy_identity_ok']) and truth(row['settlement_balance_ok'])),key)
        source=ledger[key,]
        check(source['case']==config['source_case'],key)
        payload=dict(schema_version='objective3.reviewer-revision-source-trade.v1',
                     trade_id=key,**{k:int(source[k]) for k in ('proposed_mwh','network_approved_mwh')+ENERGY})
        payloads[cond,trial].append(dict(
            schema_version='objective3.reviewer-revision-iot-audit.v1',condition=cond,trial=int(trial),
            trade_id=key,source_trade_sha256=sha(canonical(payload)).hex(),
            terminal_state='completed' if complete else 'failed_closed',within_deadline=on_time,
            completion_latency_ms=latency,retry_messages=retries,
            **{k:int(source[k]) if complete else -1 for k in ENERGY}))
        groups[cond].append(dict(trade_id=key, events=len(events), retry=retries,
                                 undelivered=sum(e['gateway_reason']=='not_delivered' for e in events),
                                 duplicates=sum(e['gateway_reason']=='duplicate sequence' for e in events),
                                 reordered=sum(e['gateway_reason']=='out-of-order sequence' for e in events),
                                 recovered=recovered,latency_ms=latency,deadline=on_time,
                                 directly_affected=any(e['fault_action']!='none' for e in primary)))
    roots=audit_trial_roots(raw/'iot_fault_audit_roots.csv',payloads,'iot_fault',config)
    summary=[]
    old=index(read(raw/'iot_fault_summary.csv'),'condition')
    for cond,rows in groups.items():
        for label,selected in [('all',rows),('directly_affected',[x for x in rows if x['directly_affected']])]:
            delays=[x['latency_ms'] for x in selected if x['latency_ms']>=0]
            n=len(selected)
            met=sum(x['deadline'] for x in selected)
            retry=sum(x['retry'] for x in selected)
            recovered=sum(x['recovered'] for x in selected)
            summary.append(dict(condition=cond,subset=label,attempts=n,
                                unique_trade_ids=len({x['trade_id'] for x in selected}),
                                event_rows=sum(x['events'] for x in selected),completed=len(delays),
                                undelivered_messages=sum(x['undelivered'] for x in selected),
                                duplicate_rejections=sum(x['duplicates'] for x in selected),
                                order_rejections=sum(x['reordered'] for x in selected),
                                primary_completed=len(delays)-recovered,recovered=recovered,
                                deadline_ms=horizon,within_deadline=met,late_completed=len(delays)-met,
                                incomplete=n-len(delays),on_time_pct=100*met/n if n else None,
                                retries=retry,retries_per_attempt=retry/n if n else None,
                                mean_completion_ms=mean(delays) if delays else None,
                                p95_completion_ms=upper95(delays),max_completion_ms=max(delays,default=None)))
            if label=='all':
                prior=old[cond,]
                check(int(prior['trade_attempts'])==n and int(prior['recovered_trades'])==recovered,cond)
                check(math.isclose(float(prior['deadline_completion_pct']),100*met/n) and
                      math.isclose(float(prior['retry_messages_per_trade']),retry/n) and
                      math.isclose(float(prior['p95_virtual_completion_latency_ms']),upper95(delays)),cond)
    save(out,'fault_latency_and_recovery',summary)
    return roots,summary


def audit_gas(raw,out):
    pre=index(read(raw/'novelty_audit_replay.csv'),'plan_interval_id')
    metadata=json.loads((raw/'novelty_blockchain_metrics.json').read_text())
    batches=metadata['batches']
    check(len(batches)==metadata['batch_count'],'Batch count mismatch')
    flags=('replay_success','pre_delivery_plan_replay_verified','plan_payload_hashes_verified',
           'plan_receipt_verified','plan_commitment_timing_verified','on_chain_plan_query_verified',
           'plan_market_network_decision_verified')
    for row in pre.values():
        check(all(truth(row[f]) for f in flags), row['plan_interval_id'])
    for name in ('interval_id','plan_transaction_hash','evidence_commitment_sha256'):
        check(len({r[name] for r in pre.values()})==len(pre), f'Duplicate {name}')
    for name in ('transaction_hash','batch_id','merkle_root','ipfs_cid'):
        check(len({r[name] for r in batches})==len(batches),f'Duplicate {name}')
    check(not {r['transaction_hash'] for r in batches}.intersection(
        r['plan_transaction_hash'] for r in pre.values()),'Duplicate transaction across phases')
    offset=0
    for i,b in enumerate(batches):
        check(b['batch_index']==i and b['record_count']>0,'Bad batch boundaries')
        payload=dict(schema_version='objective3-batch-id/1.0',offset=offset,merkle_root=b['merkle_root'])
        check(sha(canonical(payload)).hex()==b['batch_id'],f'Batch identifier {i}')
        check(b['proofs_verified'] is True and b['besu_status']==b['ipfs_status']=='success',i)
        check(math.isclose(b['gas_used']/b['record_count'],b['effective_gas_per_record']),i)
        offset+=b['record_count']
    check(offset==len(pre)==metadata['record_count'],'Pre/post record count mismatch')
    before=sum(int(r['plan_gas_used']) for r in pre.values())
    after=sum(b['gas_used'] for b in batches)
    gas=[]
    for name,total,transactions,latencies in [
            ('pre_delivery_plan',before,len(pre),[int(r['plan_latency_microseconds'])/1000 for r in pre.values()]),
            ('post_delivery_batch',after,len(batches),[r['besu_latency_ms'] for r in batches]),
            ('combined_excluding_deployment',before+after,len(pre)+len(batches),[])]:
        gas.append(dict(phase=name,transactions=transactions,control_intervals=offset,
                        total_gas=total,gas_per_interval=total/offset,
                        mean_transaction_latency_ms=mean(latencies) if latencies else None,
                        p95_transaction_latency_ms=upper95(latencies)))
    save(out,'gas_by_phase',gas)
    return pre,gas




def stage_link(record, replay):
    """Check each five-stage digest chain and Merkle root with independent serialization."""
    events=[]
    previous=None
    sections=(
        ('forecast', ('pv_forecast_mw','ev_forecast_mw','uncertainty_bounds','model_versions')),
        ('schedule', ('active_ev_state_summary','scheduler_output')),
        ('network', ('proposed_trades','network_validation')),
        ('delivery', ('meter_observations','loss_mwh')),
        ('settlement', ('settlement',)))
    for sequence,(stage,keys) in enumerate(sections):
        subset={'schema_version':'objective3-stage-sections/1.0', **{key:record[key] for key in keys}}
        linked=dict(schema_version='objective3-stage-link/1.0',interval_id=record['interval_id'],
                    section_sha256=sha(canonical(subset)).hex())
        body=dict(schema_version='objective3-audit-event/1.0',sequence=sequence,stage=stage,
                  timestamp=record['forecast_origin'],previous_sha256=previous,payload=linked)
        previous=sha(canonical(body)).hex()
        events.append({**body,'commitment_sha256':previous})
    check(replay['final_commitment_sha256']==previous,'Final stage commitment')
    verify_trial(events,replay['stage_merkle_root'])


def raw_cid(payload):
    """Compute the CIDv1 raw SHA-256 identifier for one unchunked block."""
    import base64
    check(len(payload)<=262144, 'This comparison assumes a single IPFS block')
    return 'b'+base64.b32encode(bytes.fromhex('01551220')+sha(payload)).decode().lower().rstrip('=')


def check_plan_trade(t, decision, evidence, raw, parsed_proposal, differences):
    """Validate each representation before comparing independently rounded quantities."""
    key = t['trade_id']
    for name in ('seller_id', 'buyer_id', 'trade_id'):
        check(decision[name] == evidence[name] == t[name], f'Party or trade mismatch {key}')
    for name, field in [('proposed_energy_mwh', 'proposed_mwh'),
                        ('network_approved_energy_mwh', 'network_approved_mwh'),
                        ('unit_price_microcurrency_per_kwh', 'energy_price_microcurrency_per_kwh')]:
        check(decision[name] == int(t[field]), f'Plan {name} {key}')
    check(decision['network_predicted_received_energy_mwh'] == scaled(raw['received_kwh']), key)
    check(decision['network_predicted_loss_mwh'] == scaled(raw['loss_kwh']), key)
    # Evidence serializes the original pandas-parsed proposal in canonical half-even units.
    check(evidence['proposed_mwh'] == scaled(parsed_proposal, ROUND_HALF_EVEN), key)
    deltas = dict(
        evidence_minus_plan_proposed_mwh=evidence['proposed_mwh'] - int(t['proposed_mwh']),
        sent_minus_approved_mwh=int(t['sent_mwh']) - int(t['network_approved_mwh']),
        received_minus_predicted_mwh=int(t['received_mwh']) - decision['network_predicted_received_energy_mwh'],
        loss_minus_predicted_mwh=int(t['loss_mwh']) - decision['network_predicted_loss_mwh'],
    )
    check(max(map(abs, deltas.values())) <= 1, f'Delta larger than 1 mWh {key}')
    if any(deltas.values()):
        differences.append(dict(trade_id=key, proposed_kwh_csv=raw['proposed_kwh'],
                                proposed_kwh_parsed=parsed_proposal, **deltas))


def check_envelope(plan, envelope, pre, settlements, network, parsed, differences):
    record=envelope['record']
    slot=plan['interval_id']
    replay=pre[slot,]
    check(record['interval_id']==replay['interval_id'],slot)
    check(sha(canonical(record)).hex()==envelope['commitment_sha256']==
          replay['evidence_commitment_sha256'],f'Envelope {slot}')
    stage_link(record,replay)
    anchor=record['pre_delivery_plan_anchor']
    check(anchor['interval_id']==slot and all(plan[k]==v for k,v in anchor.items()),slot)
    check(plan['submission_status']=='success' and plan['receipt_status']==1 and
          plan['transaction_hash']==replay['plan_transaction_hash'] and
          plan['gas_used']==int(replay['plan_gas_used']) and
          plan['block_number']==int(replay['plan_block_number']) and
          plan['latency_microseconds']==int(replay['plan_latency_microseconds']),slot)
    check(plan['commitment_timing']=='before_physical_session_delivery' and
          plan['delivery_started_after_commitment'] and plan['delivery_completed'] and
          0 < plan['commitment_completed_monotonic_ns'] <= plan['delivery_started_monotonic_ns']
          <= plan['delivery_completed_monotonic_ns'],slot)
    for k in ('state','pv_forecast','ev_forecast','uncertainty','schedule'):
        check(sha(canonical(plan[k+'_payload'])).hex()==plan[k+'_commitment']==anchor[k+'_commitment'],slot)
    identity=dict(schema_version='objective3-plan-interval-id/1.0',timestamp_utc=plan['timestamp'],
                  state_commitment=plan['state_commitment'])
    check(sha(canonical(identity)).hex()==slot and
          datetime.fromisoformat(record['forecast_origin'])==datetime.fromisoformat(plan['timestamp']),slot)
    schedule=plan['schedule_payload']
    decision=schedule['market_network_decision']
    check(sha(canonical(decision)).hex()==plan['market_network_decision_commitment']==
          schedule['market_network_decision_commitment'],slot)
    planned = index(decision['trades'], 'trade_id')
    proposed = index(record['proposed_trades'], 'trade_id')
    check(planned.keys() == proposed.keys() == index(settlements, 'trade_id').keys(),
          f'Trade membership {slot}')
    meter=index(record['meter_observations'],'trade_id','side')
    check(len(meter)==2*len(settlements),slot)
    for t in settlements:
        key = t['trade_id']
        check_plan_trade(t, planned[key,], proposed[key,], network[key,], parsed[key], differences)
        for side,field,who in [('seller_sent','sent_mwh','seller_id'),('buyer_received','received_mwh','buyer_id')]:
            obs=meter[t['trade_id'],side]
            check(obs['energy_mwh']==int(t[field]) and obs['participant_id']==t[who],t['trade_id'])
            check(obs['source_kind'] == t['delivery_source_kind'] == 'simulated', t['trade_id'])
    for field,record_field in zip(ENERGY,('sent_energy_mwh','delivered_energy_mwh','loss_mwh')):
        check(sum(int(t[field]) for t in settlements)==record[record_field],slot)
    for field in MONEY:
        check(sum(int(t[field]) for t in settlements)==record['settlement'][field],slot)
    check(record['settlement_micro_currency']==record['settlement']['buyer_payment_microcurrency'],slot)
    return record


def audit_envelopes(source,pre,ledger,out):
    """Link plan, meter and settlement rows to the restored offline C12 evidence archive."""
    import pandas as pd
    network_path = source / 'intermediate/c12_risk_digital_testbed/network_validated_trades.csv'
    network = index((r for r in read(network_path) if r['network_record_type'] == 'trade'), 'trade_id')
    parsed = pd.read_csv(network_path, usecols=['trade_id', 'proposed_kwh']).set_index(
        'trade_id', verify_integrity=True)['proposed_kwh'].to_dict()
    differences = []
    raw=source/'audit'
    batches=json.loads((raw/'novelty_blockchain_metrics.json').read_text())['batches']
    trades=defaultdict(list)
    for row in ledger.values():
        if row['case'].startswith('C12_'):
            trades[row['plan_interval_id']].append(row)
    check(network.keys() == {(r['trade_id'],) for group in trades.values() for r in group},
          'C12 source and ledger trade keys')
    plans_seen=set()
    checks=[]
    with (raw/'c12_plan_commitments.jsonl').open() as p, (raw/'novelty_interval_evidence.jsonl').open() as q:
        for b in batches:
            rows=[]
            for _ in range(b['record_count']):
                plan=json.loads(next(p))
                slot=plan['interval_id']
                check(slot not in plans_seen, f'Repeated plan {slot}')
                plans_seen.add(slot)
                rows.append(check_envelope(plan, json.loads(next(q)), pre, trades[slot],
                                           network, parsed, differences))
            root=b['merkle_root']
            paths=verify_trial(rows, root)
            block=canonical(dict(schema_version='objective3-ipfs-batch/1.0',merkle_root=root,records=rows))
            cid=raw_cid(block)
            check(len(block)==b['ipfs_record_size_bytes'] and cid==b['ipfs_cid'],f'IPFS payload {cid}')
            checks.append(dict(batch_index=b['batch_index'],record_count=len(rows),
                               settlement_count=sum(len(x['proposed_trades']) for x in rows),
                               verified_paths=paths,matched_merkle_root=root,
                               matched_ipfs_cid=cid,payload_bytes=len(block)))
        check(not p.read().strip() and not q.read().strip(),'Unlinked JSONL rows')
    check(len(plans_seen)==len(pre),'Unlinked plans')
    save(out,'c12_offline_batch_checks',checks)
    fields = ['trade_id', 'proposed_kwh_csv', 'proposed_kwh_parsed', 'evidence_minus_plan_proposed_mwh',
              'sent_minus_approved_mwh', 'received_minus_predicted_mwh', 'loss_minus_predicted_mwh']
    save(out, 'c12_plan_evidence_rounding', differences, fields)
    print('C12 fields with unit-level differences:',
          {k: sum(r[k] != 0 for r in differences) for k in fields[3:]})
    print('Rebuilt C12 plan payload links, evidence and stage chains:', len(plans_seen),
          'Matched Merkle roots and single-block IPFS CIDs:',len(checks))


def audit_decisions(inputs,out):
    """Compare the same seven columns and reader precision used by the digital testbed."""
    import pandas as pd
    ids=['timestamp','microgrid_id']
    quantities=['scheduled_kwh','planned_buy_kwh','planned_sell_kwh','grid_import_kwh',
                'pv_used_kwh','p2p_sent_kwh','p2p_delivered_kwh']
    table=pd.read_csv(inputs/'novelty_case_interval_results.csv',usecols=['case']+ids+quantities)
    test=pd.read_csv(inputs/'c12_risk_digital_testbed/case_interval_results.csv',usecols=ids+quantities)
    def ordered(frame):
        data=frame[ids+quantities].copy()
        data['timestamp']=pd.to_datetime(data['timestamp'],utc=True)
        return data.set_index(ids,verify_integrity=True).sort_index()
    ref=ordered(table[table.case.str.startswith('C10_')])
    candidate=ordered(test)
    stored=ordered(table[table.case.str.startswith('C12_')])
    check(ref.index.equals(candidate.index) and candidate.equals(stored),'Decision row alignment')
    check(not ref.isna().any().any() and not candidate.isna().any().any(), 'Missing decision value')
    result=[]
    for k in quantities:
        a,b=ref[k],candidate[k]
        largest=(a-b).abs().max()
        mismatches=((a*MILLION).round()!=(b*MILLION).round()).sum()
        check(largest<=1e-12 and mismatches==0,f'Decision column {k}')
        result.append(dict(quantity=k,paired_rows=len(a),max_abs_diff_kwh=largest,
                           integer_mwh_differences=mismatches))
    save(out,'c12_vs_c10_decisions',result)
    print('C10 versus C12 decision rows:',len(ref),'with',len(result),'quantities')


def plots(out,meters,transport,gas):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink='#1d364a'
    teal='#007c78'
    amber='#ab5124'
    muted='#b7cbd5'
    plt.rcParams.update({'font.size':9,'axes.labelcolor':ink,'axes.titlecolor':ink,'text.color':ink,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
                         'axes.edgecolor':muted, 'xtick.color':ink,'ytick.color':ink,
                         'axes.axisbelow':True,'pdf.fonttype':42,'axes.titleweight':'bold'})
    def finish(fig,name):
        fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
        fig.savefig(out/(name+'.png'),dpi=360)
        plt.close(fig)
    def panel(axis,title,unit):
        axis.set_title(title,loc='left',pad=10,fontsize=10)
        axis.grid(axis='x',color='#dee6e9',lw=.7)
        axis.tick_params(axis='y',length=0,pad=5)
        axis.set_xlabel(unit)
    rows=[r for r in transport if r['subset']=='all']
    labels=['Control','Delay','Packet loss','Duplication','Reordering','Broker outage',
            'Publisher failure','Subscriber failure','Node failure']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.4,3.55),sharey=True,layout='constrained')
    y=list(range(len(rows)))
    on=[r['on_time_pct'] for r in rows]
    delay=[r['p95_completion_ms'] for r in rows]
    ax.barh(y,on,color=teal,height=.55)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set(xlim=(0,124),xticks=[0,25,50,75,100])
    bx.barh(y,delay,color=[amber if m>1000 else ink for m in delay],height=.55)
    bx.set(xlim=(0,2120),xticks=[0,500,1000,1500,2000])
    bx.axvline(1000,ls='--',color=amber,lw=1)
    for i,(percent,ms) in enumerate(zip(on,delay)):
        ax.text(percent+2,i,f'{percent:.1f}',va='center',fontsize=8)
        bx.text(ms+36,i,f'{ms}',va='center',fontsize=8)
    panel(ax,'(a) Completed within 1 s','Share of 720 attempts (%)')
    panel(bx,'(b) Virtual p95 latency','Time to both meter arrivals (ms)')
    finish(fig,'fault_completion')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.5,2.55),layout='constrained')
    noise={r['subset']:r for r in meters if r['condition']=='measurement_noise'}
    points=[noise[x] for x in ('all','exposed')]
    values=[p['mae_microcurrency'] for p in points]
    ax.barh([1,0],values,color=[ink,amber],height=.46)
    ax.set_yticks([1,0],[f"All accepted\n(n = {points[0]['settled']})",
                        f"Exposed only\n(n = {points[1]['settled']})"])
    ax.set(xticks=[0,10,20,30],xlim=(0,max(values)*1.38))
    panel(ax,'(a) Noise arm payment MAE','Microcurrency units')
    for i,v in enumerate(values):
        ax.text(v+.65,1-i,f'{v:.3f}',va='center',fontsize=8)
    g=[row['gas_per_interval']/1000 for row in gas]
    bx.barh([2,1,0],g,color=[ink,muted,teal],height=.55)
    bx.set_yticks([2,1,0],['Plan','Batch','Both'])
    bx.set(xticks=[0,100,200],xlim=(0,max(g)*1.36))
    panel(bx,'(b) Mean gas per interval','Thousands of gas units')
    for i,v in enumerate(g):
        bx.text(v+7,2-i,f'{v:.2f}',va='center',fontsize=8)
    finish(fig,'noise_and_gas')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results_targeted/delivery')
    args=parser.parse_args()
    out=args.output_dir.resolve()
    out.mkdir(exist_ok=True,parents=True)
    source=ROOT/'results_transaction_authoritative'
    raw=ROOT/'results_reviewer_revision/iot_meter'
    cfg=ROOT/'configs/reviewer_revision_iot_meter.yaml'
    config=json.loads(cfg.read_text())
    old=json.loads((raw/'run_metadata.json').read_text())
    check(sha(cfg.read_bytes()).hex()==old['config_sha256'],'Meter configuration has changed')
    check(sha((ROOT/config['source_settlement_csv']).read_bytes()).hex()==old['source_sha256'],
          'Original settlement source has changed')
    pre,gas=audit_gas(source/'audit',out)
    ledger,rounding=audit_ledger(out,source/'intermediate',pre)
    print(f'Checked {len(ledger):,} trade and ledger pairs. C10/C12 rounding differences: {rounding}.')
    print('Gas per interval, excluding deployment:',gas[-1]['gas_per_interval'])
    meter_roots, meters=meter_audit(raw,ledger,config,out)
    for row in meters:
        if row['condition']=='measurement_noise':
            print(row)
    fault_roots, transport=fault_audit(raw,ledger,config,out)
    save(out,'trial_proof_check',fault_roots+meter_roots)
    print('Root and regenerated proof checks:',len(fault_roots),'fault trials,', len(meter_roots),'meter trials,',
          sum(r['verified_paths'] for r in fault_roots+meter_roots),'paths')
    for r in transport:
        if r['subset']=='all':
            print(r['condition'],r['within_deadline'],'of',r['attempts'],'within deadline,',
                  r['p95_completion_ms'],'ms virtual p95')
    audit_envelopes(source,pre,ledger,out)
    audit_decisions(source/"intermediate",out)
    plots(out,meters,transport,gas)
    provenance = [cfg,raw/'run_metadata.json',*sorted(raw.glob('*.csv')),
                  source/'audit/novelty_audit_replay.csv',source/'audit/novelty_blockchain_metrics.json',
                  source/'audit/novelty_interval_evidence.jsonl',source/'audit/c12_plan_commitments.jsonl',
                  source/'intermediate/novelty_case_interval_results.csv',
                  source/'intermediate/c12_risk_digital_testbed/case_interval_results.csv',
                  source/'intermediate/c12_risk_digital_testbed/network_validated_trades.csv',
                  source/'intermediate/novelty_settlement.csv',
                  source/'intermediate/novelty_network_validated_trades.csv', Path(__file__).resolve()]
    save(out,'input_hashes',[{'path':f.relative_to(ROOT).as_posix(),'sha256':sha(f.read_bytes()).hex()}
                             for f in provenance])
    print('Offline archival reconciliation passed. No external service was contacted.')


if __name__=='__main__':
    main()
