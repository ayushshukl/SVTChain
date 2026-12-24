# R06 · January 2019 exploratory replay

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

This rerun replaces the original January replay. Use the new R06 table if describing this sensitivity check. The paired traces support a software simulation under a clock assumption. The 2017–2019 irradiance CSV omits source coordinates and clock metadata. Use the separate R06B study for evidence from a geotagged irradiance file.

## Why both cases were rerun

The earlier code reused a day-based partition designed for the main bootstrapped benchmark. The ACN decoder accepted 298 traces and rejected two. Of the 206 source IDs in the older training pool, 147 arrived on or after the January replay cutoff. Moving a source session onto an earlier calendar date did not make it a historical observation. Of the 19 scored sessions, 11 unique source IDs appeared in **each** old sampled history. The aggregate load history contained 97 sampled rows linked to those IDs, and the structured event history contained 113. These counts describe reused source rows, not the number of predictions whose values changed.

The diagnostic option in `scripts/check_r06.py` reconstructs both superseded samplers after loading the source data. The diagnostic samples never enter model fitting or optimization. The corrected run uses a single native history across point, probabilistic and structured EV forecasts. Both C4 and C10 were refitted, rescheduled, network screened and settled over the full window.

## Data and assumptions

- The EV history starts at local midnight on 1 January 2018. A valid source session must arrive within the history and depart strictly before the 1 January 2019 cutoff. This gives 82 candidates across the available garages. Of these, 68 have feasible whole control slots. California Garage 01 contributes 48 and California Garage 02 contributes 20. There are 49 local dates with eligible arrivals. The last eligible raw departure was at 14:50:15 Pacific time on 21 December 2018.
- The scored window covers 1–30 January 2019 in Pacific time, with 2,880 quarter-hour intervals per case. The original garage and scoring rule are retained. California Garage 02 contributes 30 candidate sessions. Eleven lack sufficient full control slots and are excluded. The 19 eligible sessions account for 123.562824 kWh. Zero raw session IDs overlap the historical and scored pools, including exclusions.
- In each period, sort candidate sessions by raw arrival and source ID and assign them cyclically to five logical zones. Ceiling arrival and flooring departure to 15-minute boundaries preserves only complete control slots. The raw times remain available in separate columns. Both periods use an earliest-charge load profile of the eligible sessions. An unrecorded session contributes zero modeled load. The sparse trace cannot establish actual garage utilization.
- The ACN delivery proxy uses the maximum observed cumulative session energy. The charging ceiling is the larger of the 99th percentile of positive trace power and the mean power needed to deliver that energy over the connection. Eligibility, required energy, departure and charging limits are retrospective replay assumptions. Report service rates only for the eligible subset.
- Interpret solar rows as fixed UTC−8 and convert instants to Pacific civil time. Pre-window rows cover 2017–2018. The simulated PV output in each zone equals its assumed capacity times GHI clipped to 0–1,000 W/m² and divided by 1,000. Capacities are 12, 10, 8, 14 and 9 kW. The solar clock and location remain unverified. No physical co-location, metered PV, field deployment, clock synchronization or hardware-in-the-loop validation is implied.
- Model fitting and calibration exclude scored targets. During scoring the rolling predictors use available lags, and the controller observes current PV and the modeled state of connected vehicles. The 30 scenarios at each C10 solve use the project's joint uncertainty model. An eight-slot controller covers two hours. No January source session is reused to construct pre-window training data.

## Corrected results

The prior columns show superseded results for traceability. Use the corrected columns for any new analysis.

| Quantity | C4 prior | C4 corrected | C10 prior | C10 corrected |
|---|---:|---:|---:|---:|
| Grid import (kWh) | 44.965932 | 45.341030 | 48.984094 | 50.128482 |
| Grid energy cost (USD) | 10.285301 | 10.390328 | 11.352566 | 11.500493 |
| Peak grid power (kW) | 6.441136 | 6.441136 | 6.441136 | 6.441136 |
| P2P delivered (kWh) | 44.261731 | 41.888844 | 38.428170 | 35.427040 |

Both methods delivered the full 123.562824 kWh proxy to the 19 eligible sessions by their deadlines. The 11 excluded sessions represent 51.477849 kWh. The included subset accounts for 70.59% of the candidate energy. Each case has zero post-screen violations and zero back-off events. This lightly loaded replay provides no evidence about congestion relief.

On this replay C10 drew 4.787452 kWh more grid energy than C4, cost USD 1.110166 more for grid energy and delivered 6.461804 kWh less P2P energy. The peaks were identical. The sparse eligible subset and the assumed solar clock limit generalization.

The verifier reconciled 287 C4 and 266 C10 trades with network approvals and integer settlement records. The maximum reported case energy residual was 2.01e-14 kWh. All 257 C4 and 286 C10 optimization origins fell within windows that allowed the full forecast horizon. Each C10 origin includes 30 scenarios. All 24 output file digests and the five R06 validation gates passed.

## Reproduce and verify

Run from the project root with its pinned Python environment. Leave `OBJECTIVE3_CONFIG_ROOT` unset for this study.

```bash
python -m pytest -q tests/test_reviewer_synchronized_replay.py
python -u scripts/17_run_synchronized_replay_revision.py
python -u scripts/check_r06.py --legacy-audit logs/targeted/sync_superseded_overlap.csv
```

The canonical output directory is `results_reviewer_revision/synchronized_replay/`. It contains raw source references, aligned sessions and exclusions, historical and scored power traces, forecast selection and coverage summaries, case and interval metrics, network states, settlements, runtime logs and the R06 table and figure. The daily totals use Pacific dates. `manifest.csv` lists SHA-256 digests for the files produced by the run. A fresh run can have different runtime and rendering bytes.

`c10_scenario_inputs.jsonl.gz` archives the combined forecast tensors before alignment and the exact aligned tensors, probabilities and metadata used by the C10 optimizer. The verifier recomputes the parent and aligned hashes independently. It checks the separate structured EV digest by reference because the pre-combination structured component is not archived as a distinct tensor. It also checks the source selection, both profile reconstructions, forecast coverage table dimensions, table metrics, interval energy balances, network feasibility flags, integer ledger identities and rounding of approved trades. The verifier compares recalculated scalar quantities to the archived values with absolute tolerance 1e-9. Approved energy uses half a milliwatt-hour rounding tolerance plus a small numerical allowance. The verifier does not rerun the optimizer, the AC power flow or the forecast fit. Source parsing uses the project's ACN decoder.

The execution, regression test and verification records are `logs/targeted/sync_run.txt`, `logs/targeted/sync_tests.txt` and `logs/targeted/sync_verify.txt`. The diagnostic file `logs/targeted/sync_superseded_overlap.csv` lists each sampled overlap in the superseded histories.
