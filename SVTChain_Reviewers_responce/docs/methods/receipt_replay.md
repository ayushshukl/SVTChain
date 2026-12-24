# Synthetic audit receipt replay

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

This additional experiment asks how quickly a client could confirm an audit batch if requests or acknowledgements were interrupted. The simulation starts when a batch is ready to publish. It ends when the client receives an acknowledgement (ACK) or reaches a fixed cutoff. Server commitment and client confirmation are separate outcomes.

## Inputs and assumptions

The input contains 192 verified C12 batches of 15 intervals each. [The offline audit](delivery.md) reconstructed every Merkle root and IPFS content identifier from the saved records. The replay rechecks the batch identifiers and links the matched results to the original measurements in `results_transaction_authoritative/audit/novelty_blockchain_metrics.json`.

Each batch retains its own observed IPFS add time and Besu submission-to-receipt time. Their sum supplies its virtual service duration, consistent with the serial calls in `scripts/10_run_blockchain.py`. These paired sums range from 196.307 to 1,085.029 ms. Each condition reuses the same 192 pairs. There are 1,344 simulated exposures to 192 distinct batches. The experiment is a deterministic sensitivity study. It makes no estimate of the prevalence of the faults.

The replay borrows the following settings from the transport model in `configs/reviewer_revision_iot_meter.yaml` as **experimental assumptions for the auditor**.

- The client targets 1,000 ms and retries after a 100 ms backoff, at most twice. Attempts are at 0, 1,100 and 2,200 ms. The final cutoff is inclusive at 3,200 ms. An ACK during backoff cancels the next retry.
- A transient admission outage lasts either 900 or 1,400 ms from batch readiness. Requests during that interval are dropped. A persistent outage blocks all three requests. A successful request initiates a single write that continues even if the client times out.
- The simulation treats the end of the recorded service duration as the moment a commitment becomes observable. The primary ACK is normally immediate at this point. If the first ACK is lost, a retry reads back the matching record. If all ACKs are lost, readback replies are lost too. The model assigns zero additional time to local checks, ACK delivery and successful readbacks because the archive has no separate timings for those steps. The resulting latencies are optimistic under these assumptions.
- A store indexed by batch ID models the uniqueness rule of `recordBatch` in `contracts/ForecastTradeAudit.sol`. A subsequent request for an in-flight key cannot start another write. The repeated-batch condition offers a second identical write immediately after the first. The model checks the key, root, CID and record count and prevents the duplicate. A conflicting payload raises an error. The simulation assumes a retained index and a single client per batch. It does not test concurrent clients or a production recovery agent.

## Results

| Simulated condition | ACK by 1 s | ACK by 3.2 s | Committed by 3.2 s | Pending writes at 3.2 s | p95 of received ACKs (ms) |
|---|---:|---:|---:|---:|---:|
| Control | 156 | 192 | 192 | 0 | 1,073.77 |
| Repeated batch | 156 | 192 | 192 | 0 | 1,073.77 |
| First ACK lost | 0 | 192 | 192 | 0 | 1,100.00 |
| 900 ms admission outage | 0 | 192 | 192 | 0 | 2,173.77 |
| 1,400 ms admission outage | 0 | 156 | 156 | 36 | 3,195.89 |
| Persistent admission outage | 0 | 0 | 0 | 0 | — |
| All ACKs lost | 0 | 0 | 192 | 0 | — |

Each row has 192 batches. The p95 uses the higher order statistic on ACKs received by the cutoff. A dash means no ACK was received. In the control, all 36 missed targets arrived during the first backoff. The 900 ms outage moved service start to 1,100 ms and the 1,400 ms outage to 2,200 ms. In the latter case, 36 batches representing 540 intervals were still in flight when the client stopped waiting. Those writes completed later in the model. Persistent admission loss prevented every write. Persistent reply loss left every write committed but unconfirmed from the client's perspective. The repeated-batch guard prevented all 192 duplicate writes under the stated model.

These timing results exclude batch formation, forecasting, control, meter transport, physical delivery, settlement, local proof generation, queueing across batches and additional network round trips. The original timings came from successful service calls. They do not capture retry costs or service degradation following an outage. The replay made no live calls, incurred no new gas, and supplies no evidence of complete physical end-to-end delay. The meter transport and audit clocks have different origins and use different campaigns. Their percentiles cannot be added to infer a full-loop latency.

## Reproduce and verify

Use the project environment. From the project root, run the first command if the offline audit outputs are absent or their inputs have changed.

```bash
python -u scripts/targeted/audit_delivery.py
python -u scripts/targeted/replay_audit_receipts.py
python -m pytest -q tests/test_targeted_receipts.py
```

Read `results_targeted/delivery/receipt_trials.csv` for each batch timeline and `receipt_summary.csv` for the seven conditions. The figure is in `receipt_replay.pdf` and `receipt_replay.png`. Source hashes are in `receipt_inputs.csv`. The logs are `logs/targeted/delivery_receipts.log` and `logs/targeted/delivery_receipts_tests.log`. The saved-output test independently derives each receipt and commitment time from fixed start times plus the original paired durations, checks the observed masks for lost acknowledgements and recomputes each conditional p95. Other tests cover exact deadline ties, in-flight work, duplicate requests and payload conflicts.
