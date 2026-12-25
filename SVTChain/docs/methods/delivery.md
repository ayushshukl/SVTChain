# Recomputed delivery and settlement diagnostics

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

The offline audit uses the saved C8–C12 trades and the communication fault campaign. It preserves all original ledger amounts, timestamps, roots and decisions. See `recovered_files.csv` for restored evidence files. The separate [audit receipt replay](receipt_replay.md) models faults after a batch is ready.

## Reproduce

Use the project environment and run from the project root.

```bash
export PYTHONPATH="$PWD/src"
python -u scripts/targeted/audit_delivery.py
python -m pytest -q tests/test_targeted_delivery.py
```

Read the outputs under `results_targeted/delivery/`. Input digests appear in `input_hashes.csv`. The execution and unit-test logs are `logs/targeted/delivery_run.log` and `logs/targeted/delivery_tests.log`. The figures `fault_completion` and `noise_and_gas` are available as vector PDFs and 360 dpi PNGs. Each p95 in this correction uses the sorted observation at zero-based position `ceil(0.95 × (n − 1))`. An empty error or latency field means the relevant sample is empty.

## Transport delays and retries

There are 30 trials of 24 C10 trades per condition, drawn with reuse across trials. Each condition contains 720 attempts and 616 distinct trade IDs. The completion clock runs from the earlier scheduled primary publication to the later accepted meter arrival, including recovery. A trade counts as directly affected when at least one of its two primary messages has a recorded fault action. A retry is a message. One trade can need two messages.

| Condition | Within 1 s, all attempts | Within 1 s, directly affected | Retry messages | Virtual p95, all (ms) |
|---|---:|---:|---:|---:|
| Control | 720/720 | — | 0 | 16 |
| Delay | 720/720 | 269/269 | 264 | 516 |
| Packet loss | 720/720 | 267/267 | 300 | 433 |
| Duplication | 720/720 | 278/278 | 0 | 16 |
| Reordering | 720/720 | 268/268 | 150 | 442 |
| Broker or link outage | 540/720 | 0/180 | 300 | 1,164 |
| Publisher failure | 685/720 | 26/61 | 61 | 998 |
| Subscriber failure | 640/720 | 194/274 | 300 | 1,034 |
| Node failure | 404/720 | 0/316 | 316 | 1,737 |

The 14,951 events include 1,277 undelivered messages, 414 sequence-order rejections and 300 duplicate rejections. The gateway accepted two observations for every completed trade. Of 6,480 attempts, 5,001 completed without retries and 1,479 recovered using 1,691 retry messages. Across the conditions, 5,869 met the 1 s target and 611 finished late. All directly affected trades in the broker and node outage conditions missed that target.

The bounded recovery model supplies working retry paths after the disturbance. The results describe the listed conditions only. They do not establish performance during prolonged outages or measure wall-clock execution from forecasting to blockchain confirmation. See `fault_latency_and_recovery.csv` for both denominators and the underlying timing statistics.

## Meter readings and payment errors

The meter replay has 4,320 attempts, of which 3,233 settled and 1,087 were refused. In each perturbed condition the sampling routine rounds 35% of 24 to eight exposed trades per trial. This gives 240 exposed and 480 clean attempts. The control has 720 clean attempts. Bias, skew, dropout and conflict each rejected all 240 exposed attempts. For those subsets the conditional payment error is undefined. Refused observations have no executed payment.

| Measurement noise cohort | Settled / attempts | Mean absolute payment error | Signed mean error | p95 absolute error | Maximum absolute error |
|---|---:|---:|---:|---:|---:|
| All | 593/720 | 5.351 | −5.351 | 30 | 478 |
| Exposed | 113/240 | 28.080 | −28.080 | 97 | 478 |
| Clean | 480/480 | 0 | 0 | 0 | 0 |

All error statistics use **settled observations only** and microcurrency units. Signed error equals the executed buyer payment minus the ideal buyer payment. The arm-level average includes 480 clean, exact payments. Only 47.08% of exposed attempts settled. Of the other 127 attempts, nine were outside the 0.5% energy tolerance with a 5 mWh floor. Another 118 passed that test but exceeded the approved energy plus 1 mWh. The latter rule comes from `DeliveredEnergyRecord.__post_init__` in `src/objective3/settlement/delivered_energy.py`. Its asymmetric limit helps explain the negative signed errors among accepted observations. The refused noise cases represent 15.857694 kWh of reference deliveries across sampled attempts.

The model uses a common noise draw for the two endpoints, a copy for the redundant reading in the noise arm and a known simulated reference to enforce tolerance. A field meter lacks that reference. These data cannot establish physical calibration accuracy, independence of meter failures or synchronization performance in a deployed system. `meter_decisions.csv` provides each reconstructed first rejection reason and an optional counterfactual payment error. Missing readings have no counterfactual. `meter_denominators.csv` provides all, exposed and clean summaries.

## Ledger, decisions and rounding

The check joins 12,413 trades one-to-one with settlement rows. Every integer record satisfies sent energy = received energy + loss and buyer payment = seller credit + network charge. Each charge uses delivered mWh multiplied by its rate per kWh, divided by 1,000,000 and rounded half up separately. One mWh means one milliwatt-hour. See `ledger_by_case.csv`.

C10 and C12 each contain 2,460 trades. Buyer payments in both sum to 45,453,114 microcurrency units, split into 42,522,438 seller credits and 2,930,676 network charges. C10 reports 293,053,946 mWh sent, 293,053,233 received and 713 lost. C12 reports 293,053,943 mWh sent, 293,053,230 received and 713 lost.

- `c12_vs_c10_decisions.csv` compares seven quantities over 14,400 aligned microgrid and timestamp pairs. The largest absolute difference is 4.44 × 10⁻¹⁶ kWh. A common mWh rounding convention yields zero mismatches.
- `c12_rounding_differences.csv` identifies three half-unit ties. For each, C12 rounds the scaled floating-point meter reading down by 1 mWh relative to the C10 decimal half-up conversion, on both sides of the delivery. The payments are unchanged.
- `c12_plan_evidence_rounding.csv` compares representations within C12. Eight post-delivery proposal fields are 1 mWh below the corresponding plan after CSV parsing and decimal half-even rounding. Three of these rows also contain the meter differences above. On seven trades the separately rounded predicted loss and the integer sent-minus-received loss differ by 1 mWh in either direction. The categories overlap. These small differences preclude a claim of identical integer fields throughout.

## Evidence and gas

The script rebuilt the 270 transport and 180 meter roots and regenerated all 10,800 inclusion paths from the canonical trial fields. The original campaign recorded detection of its mutation control in each trial. Those flags are preserved as historical metadata. The committed fields exclude some diagnostics, such as retry event details and the redundant meter reading. See `trial_proof_check.csv`.

For C12, the script recomputed five plan payload commitments per interval, the decision hash, interval ID, envelope hash, five-stage digest chain and stage tree. It checked recorded receipt fields, monotonic timing order, trade membership and the two simulated observations for each of 2,460 trades. All 2,880 interval records reproduced the 192 archived 15-record Merkle roots and single-block IPFS CIDs. See `c12_offline_batch_checks.csv`. This verifies internal consistency with the saved evidence. The prior successful receipt and chain-query statuses are historical. The script makes no new MQTT, Besu or IPFS calls, and it cannot establish current availability or independently authenticate physical readings.

| Phase | Transactions | Gas | Gas per control interval | Mean transaction latency (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Pre-delivery plan | 2,880 | 594,332,808 | 206,365.558 | 806.186 | 966.210 |
| Post-delivery batch | 192 | 46,687,548 | 16,210.954 | 945.549 | 1,047.213 |
| Combined, excluding deployment | 3,072 | 641,020,356 | 222,576.513 | — | — |

The denominator in `gas_by_phase.csv` is 2,880 intervals for **both** phases. The post-delivery number alone omits the pre-delivery commitments. Transaction latency comes from the separate archived phases. A sum of phase percentiles would not provide a measured end-to-end percentile.
