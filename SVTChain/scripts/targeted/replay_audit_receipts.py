"""Offline paired sensitivity study of batch acknowledgements, never a live service.

Run audit_delivery.py first to rebuild source roots, CIDs and provenance.
This study starts once a batch is ready and uses virtual time throughout.
"""
from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean

from audit_delivery import ROOT, canonical, check, index, read, save, sha, upper95
import sys
sys.path.insert(0, str(ROOT / "src"))
from objective3.provenance_paths import historical_relative_path, matches_archived_sha256


LABELS = {
    'control': 'Control',
    'duplicate': 'Repeated batch',
    'first_ack_lost': 'First ACK lost',
    'outage_broker': '0.9 s outage',
    'outage_node': '1.4 s outage',
    'outage_persistent': 'Persistent outage',
    'all_ack_lost': 'All ACKs lost',
}


def verified_inputs(directory):
    archive = ROOT / 'results_transaction_authoritative/audit'
    metrics = archive / 'novelty_blockchain_metrics.json'
    config = ROOT / 'configs/iot_meter_validation.yaml'
    sources = [config, metrics, archive / 'novelty_interval_evidence.jsonl',
               ROOT / 'scripts/targeted/audit_delivery.py']
    prior = index(read(directory / 'input_hashes.csv'), 'path')
    for source in sources:
        key = source.relative_to(ROOT).as_posix()
        if (key,) not in prior:
            key = historical_relative_path(source)
        check((key,) in prior and matches_archived_sha256(source, prior[key,]['sha256']),
              f'Changed input {key}. Run audit_delivery.py again.')
    proof_file = directory / 'c12_offline_batch_checks.csv'
    proofs = index(read(proof_file), 'batch_index')
    batches = json.loads(metrics.read_text(), parse_float=Decimal)['batches']
    check(len(batches) == len(proofs) > 0, 'Batch evidence coverage')
    check(len(index(batches, 'batch_id')) == len(batches), 'Repeated batch ID')
    offset = 0
    for i, batch in enumerate(batches):
        proof = proofs[str(i),]
        identity = dict(schema_version='objective3-batch-id/1.0', offset=offset,
                        merkle_root=batch['merkle_root'])
        check(batch['batch_index'] == i and sha(canonical(identity)).hex() == batch['batch_id'],
              f'Batch identifier {i}')
        check(batch['record_count'] == int(proof['verified_paths']) == int(proof['record_count'])
              and batch['ipfs_cid'] == proof['matched_ipfs_cid']
              and batch['merkle_root'] == proof['matched_merkle_root']
              and batch['proofs_verified'] is True
              and batch['ipfs_status'] == batch['besu_status'] == 'success',
              f'Unverified input batch {i}')
        check(min(batch['ipfs_latency_ms'], batch['besu_latency_ms']) > 0, f'Invalid delay {i}')
        offset += batch['record_count']
    policy = json.loads(config.read_text())['transport_model']
    sources += [proof_file, directory / 'input_hashes.csv', Path(__file__).resolve()]
    return batches, policy, sources


def record_once(store, batch):
    """Model a keyed anchor and confirm that a replay carries the original payload."""
    key = batch['batch_id']
    evidence = (batch['merkle_root'], batch['ipfs_cid'], batch['record_count'])
    if key in store:
        check(store[key] == evidence, 'Batch key and stored evidence disagree')
        return False
    store[key] = evidence
    return True


def simulate(batch, condition, policy, store):
    """Advance an isolated virtual clock. A timeout never cancels an in-flight write."""
    check(condition in LABELS, 'Unknown experiment')
    soft = policy['completion_deadline_ms']
    step = soft + policy['retry_backoff_ms']
    retries = policy['maximum_retries']
    hard = soft + retries * step
    unavailable_until = {
        'outage_broker': policy['broker_network_recovery_ms'],
        'outage_node': policy['node_recovery_ms'],
        'outage_persistent': hard + 1,
    }.get(condition, 0)
    ack_lost = condition in ('all_ack_lost', 'first_ack_lost')
    service = batch['ipfs_latency_ms'] + batch['besu_latency_ms']
    start = commit = receipt = None
    source = 'unresolved'
    requests = blocked = 0
    key = batch['batch_id']
    check(key not in store, 'Expected a new batch in this scenario')
    for attempt in range(retries + 1):
        now = attempt * step
        # An acknowledgement may arrive during backoff, before the next retry.
        if commit is not None and commit <= now and not ack_lost:
            receipt, source = commit, 'direct'
            break
        requests += 1
        if now < unavailable_until:
            blocked += 1
        elif start is None:
            start, commit = now, now + service
        elif commit <= now and condition != 'all_ack_lost':
            receipt, source = now, 'readback'
            break
        # Any still pending write retains its key and is never resubmitted.
    if receipt is None and commit is not None and commit <= hard and not ack_lost:
        receipt, source = commit, 'direct'

    # Complete every accepted write, including one still in flight at the cutoff.
    # Store operations are ordered within a single independent batch timeline.
    duplicate = 0
    if commit is not None:
        check(record_once(store, batch), 'First anchor refused')
        if condition == 'duplicate':
            duplicate = int(not record_once(store, batch))
            check(duplicate == 1, 'Repeated write escaped deduplication')
    if receipt is not None:
        check(key in store and commit <= receipt <= hard, 'Receipt without an anchor')
    return dict(
        experiment='synthetic_batch_receipt', condition=condition, batch_index=batch['batch_index'],
        batch_id=key, intervals=batch['record_count'], archived_ipfs_ms=batch['ipfs_latency_ms'],
        archived_besu_ms=batch['besu_latency_ms'], deadline_ms=soft, cutoff_ms=hard,
        requests=requests, retries=requests - 1, blocked_requests=blocked,
        service_start_ms=start, simulated_commit_ms=commit, simulated_receipt_ms=receipt,
        receipt_source=source, prevented_duplicate_writes=duplicate, writes=int(key in store),
        committed_by_cutoff=int(commit is not None and commit <= hard),
        acknowledged_by_cutoff=int(receipt is not None),
        acknowledged_by_deadline=int(receipt is not None and receipt <= soft),
    )


def summarize(rows):
    received = [r['simulated_receipt_ms'] for r in rows if r['simulated_receipt_ms'] is not None]
    timely = sum(r['acknowledged_by_deadline'] for r in rows)
    committed = sum(r['committed_by_cutoff'] for r in rows)
    written = sum(r['writes'] for r in rows)
    check(0 <= timely <= len(received) <= committed <= written <= len(rows), 'Invalid totals')
    return dict(
        experiment='synthetic_batch_receipt', condition=rows[0]['condition'], batches=len(rows),
        intervals=sum(r['intervals'] for r in rows), deadline_ms=rows[0]['deadline_ms'],
        cutoff_ms=rows[0]['cutoff_ms'], on_time=timely, late_acks=len(received)-timely,
        acknowledged=len(received), committed_by_cutoff=committed, unresolved=len(rows)-len(received),
        committed_without_ack=committed-len(received), pending_at_cutoff=written-committed,
        never_submitted=len(rows)-written, total_writes=written,
        prevented_duplicate_writes=sum(r['prevented_duplicate_writes'] for r in rows),
        retries=sum(r['retries'] for r in rows),
        readbacks=sum(r['receipt_source'] == 'readback' for r in rows),
        mean_ack_ms=mean(received) if received else None, p95_ack_ms=upper95(received),
    )


def plot(directory, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, teal, rust = '#1d364a', '#007c78', '#a5471c'
    plt.rcParams.update({'font.size': 9, 'text.color': ink, 'axes.titlecolor': ink,
                         'axes.labelcolor': ink, 'axes.titleweight': 'bold', 'pdf.fonttype': 42,
                         'axes.spines.right': False, 'axes.spines.left': False, 'axes.spines.top': False,
                         'axes.edgecolor': '#a9c0ce', 'xtick.color': ink, 'ytick.color': ink})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.55), sharey=True, layout='constrained')
    fig.suptitle('Simulated audit receipts after batch formation', fontsize=11, weight='bold')
    n = summary[0]['batches']
    y = list(range(len(summary)))
    left = [0] * len(y)
    for field, label, color in [('on_time', 'By 1 s', teal), ('late_acks', 'Later', ink),
                                ('unresolved', 'No ACK', rust)]:
        counts = [row[field] for row in summary]
        ax.barh(y, counts, left=left, color=color, label=label, height=.57)
        for i, count in enumerate(counts):
            if count:
                ax.text(left[i]+count/2, i, str(count), ha='center', va='center', color='white', fontsize=8)
            left[i] += count
    ax.set(yticks=y, yticklabels=[LABELS[row['condition']] for row in summary],
           xticks=[0, n//4, n//2, 3*n//4, n], xlim=(0, n), xlabel='Batches at the 3.2 s cutoff')
    ax.invert_yaxis()
    ax.legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1), frameon=False, fontsize=8,
              handlelength=1, columnspacing=1, borderaxespad=0)
    for i, row in enumerate(summary):
        value = row['p95_ack_ms']
        if value is None:
            bx.text(60, i, 'No receipt', color=rust, va='center', fontsize=8)
        else:
            bx.barh(i, float(value), height=.57, color=ink)
            bx.text(float(value)+60, i, f'{value:,.0f}', va='center', fontsize=8)
    bx.set(xlim=(0, 3940), xticks=[0, 1000, 2000, 3000], xlabel='Virtual latency (ms)')
    bx.set_title('p95 among ACKs received', loc='left', pad=8, fontsize=9)
    bx.set_axisbelow(True)
    bx.grid(axis='x', color='#deeaef', lw=.65)
    for panel in (ax, bx):
        panel.tick_params(axis='y', length=0, pad=4)
    fig.savefig(directory / 'receipt_replay.png', dpi=360)
    fig.savefig(directory / 'receipt_replay.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results_targeted/delivery')
    directory = parser.parse_args().output_dir.resolve()
    batches, policy, sources = verified_inputs(directory)
    print('Synthetic batch-ready to receipt replay. No live requests or new blockchain records.')
    results, detail = [], []
    for condition in LABELS:
        store = {}
        rows = [simulate(batch, condition, policy, store) for batch in batches]
        summary = summarize(rows)
        check(len(store) == summary['total_writes'], 'Duplicate anchor count')
        results.append(summary)
        detail.extend(rows)
        print(condition, 'timely', summary['on_time'], 'ACKs', summary['acknowledged'],
              'commits by cutoff', summary['committed_by_cutoff'], 'p95 ms', summary['p95_ack_ms'])
    save(directory, 'receipt_trials', detail)
    save(directory, 'receipt_summary', results)
    save(directory, 'receipt_inputs',
         [dict(file=f.name, sha256=sha(f.read_bytes()).hex()) for f in sources])
    plot(directory, results)
    print('Verified unique writes and cutoff accounting for', len(detail), 'simulated batch exposures.')


if __name__ == '__main__':
    main()
