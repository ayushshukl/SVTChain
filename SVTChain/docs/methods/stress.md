# Corrected paired stress study

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

## What changed

The original novelty controller combined the default scheduler, risk and market dictionaries before solving. The per-condition grid and exchange overrides reached the network path but were missing from that final scheduler dictionary. C4 already applied them. The corrected `run_novelty_cases` resolves the overrides after all three overlays and records the effective limits, reference branch scaling and outage state in each output stream. The ordinary stress entry point rejects stale cache rows that lack the effective settings.

The correction affects the C10 rows below. Each uses the original first three complete days, 288 fifteen-minute origins, five microgrids, eight slots per forecast horizon, thirty joint scenarios, and the original CVaR and HiGHS settings. Each row in this design is evaluated with seeds 20260812 through 20260821.

| Intervention | Grid limit per site (kW) | Exchange limit per site (kW) | Branch rating multiplier | Other change |
|---|---:|---:|---:|---|
| pcc_stress | 24 | 20 | 1.00 | None |
| high_loading | 24 | 20 | 1.00 | Requested EV energy × 1.2 |
| tie_congestion | 30 | 14 | 0.05 | None |
| forecast_error_congestion | 30 | 14 | 0.05 | Available PV × 0.8 |

These are scheduler bounds. A stress setting alone does not demonstrate a binding AC constraint. Review the separate operating-state network experiments for that question.

## Reproduction

Run from the project root in the pinned Python environment. Working in a separate output directory keeps the delivered logs, timings and hashes intact. The two scripts use the included source datasets, configs and archived summary and interval files.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
out=results_local/stress
for seed in {20260812..20260821}
do
  python -u scripts/novelty/21_targeted_stress.py --seed "$seed" --output "$out" --force || exit 1
done
python -u scripts/novelty/22_verify_targeted_stress.py --output "$out"
python -m pytest -q tests/test_targeted_stress.py tests/test_stress_scenarios.py
```

The command includes `--force` to ensure a fresh fit even when there are completed files from an earlier run. Without it, complete outputs with matching settings and file hashes are preserved. Use `--force` after any source, data or model change. For verification of the packaged results alone, run the second script without `--output`. It checks the raw outputs first and recreates the derived tables and figure. The original archive lives in `results_transaction_authoritative`. Corrected files live in `results_targeted/stress`.

The run fitted each seed once over its full forecast design before applying the four interventions. During the original execution, locally trained objects for seeds 20260812–20260816 passed between training and dispatch processes through temporary binary files. Seed 20260812 reused the fit shared with the reference analysis. The portable script trains and dispatches in one process. Earlier workers compiled the full prediction index. Later workers indexed only the first three scored days after fitting, keeping every horizon and the full calibration residual library. For each seed, the joint raw draw is cached by timestamp and horizon. The simulator reconstructs measured state, aligns forecasts, solves the original LP, clears the market, screens AC feasibility and settles every case separately. The pre-market schedule saved for `forecast_error_congestion` supports the matched C9 market replay.

## Reading the results

- `Table_N10_risk_stress_summary.csv` identifies all 40 refreshed C10 rows and the 240 retained rows by `evidence_origin`. The latter comprise every C4 observation and the ten unaffected C10 interventions. Blank effective fields in unaffected legacy rows remain as recorded.
- `C10_minus_C4_pairs.csv` joins by seed and intervention. Fields ending in `_per_day` divide three-day energy and cost differences by three. `peak_grid_kw` is the difference between the two maxima over the whole three-day windows.
- `C10_minus_C4_by_condition.csv` reports descriptive means over ten paired seeds. Inspect `eligible_pairs` and service differences before interpreting costs or purchases. Each small dot represents one seed. A diamond shows the mean. The horizontal segment spans the observed range. The figure marks a condition as diagnostic whenever any pair fails the local eligibility gates. The seeds share the solar record and are sensitivity replicates.
- `corrected_minus_archived_C10.csv` describes how the reported C10 values changed on this machine. Cross-environment differences in forecast generation and LP numerics can contribute to these changes. This comparison cannot isolate the causal effect of the scheduler correction.
- `archive_consistency.csv` checks every original N10 field against the 140 per-pair source summaries and identifies the records retained here.
- `forecast_consistency_by_origin.csv` audits that each seed and origin used one raw draw across all interventions with an active solve. Baseline slots have no draw.
- `verification_summary.json` gives totals for the 40 refreshed simulations and the full paired table. Counts include repeated interventions on the same seed.
- `verification_by_run.csv` separates successful checks from application eligibility. A service shortfall is retained as an observation and never relabeled as success. A timestamp without active sessions uses the baseline path with no LP solve.
- The raw files in `seed_*/<condition>/` contain interval, EV-session, runtime, AC-state, trade and integer settlement records. Each `metadata.json` binds the applied settings and file hashes. Times were measured on shared compute with cache reuse. They should not be compared with archived runtime values as if the hardware and execution conditions were matched.

## Results of the corrected runs

The table gives paired C10 minus C4 means across ten seeds per intervention. A positive purchase or cost difference means C10 used more grid energy or spent more. The peak difference compares each controller's maximum aggregate grid power over its three days. The high-loading row is diagnostic because every pair missed EV service targets.

| Intervention | Eligible pairs | Grid change (kWh/day) | Grid cost change (USD/day) | Three-day peak change (kW) |
|---|---:|---:|---:|---:|
| pcc_stress | 10/10 | +0.1325 | +0.1050 | −1.0594 |
| high_loading | 0/10 | +0.1684 | +0.1316 | +0.0684 |
| tie_congestion | 10/10 | +0.0830 | +0.0904 | −1.3720 |
| forecast_error_congestion | 10/10 | +0.2535 | +0.1251 | −1.3720 |

Across the three eligible interventions C10 lowered mean peak power while raising mean grid purchases and grid cost. Both controllers delivered the same service within rounding in every corrected pair. In high loading, mean C10 unmet energy was 4.361 kWh per three days, mean reliability was 97.53%, and mean deadline completion was 81.68%. Across the entire 14-condition study, 80 of 140 pairs cleared all gates. Forty pairs failed service gates and twenty failed network gates. The latter all came from the two outage conditions.

The largest realized grid import at any site was 6.884 kW. The largest realized exchange was 5.418 kW. All 40 corrected simulations had zero trade back-off events. These observations show that the corrected limits were respected in the executed actions. They do not establish that either scheduler limit bound the realized actions, or that AC screening relieved an initially feasible, congested network.

## Verification and numerical limits

All 40 refreshed cases passed file and result verification. The checks reconstructed 57 summary fields per run from the saved outputs. There were 57,600 site-interval rows, 11,520 AC states, 5,686 active LP origins, 668 EV-session observations across repeated interventions and 9,188 reconciled trades. No LP required a dual-simplex retry. Maximum absolute energy imbalance was 2.23 × 10⁻¹⁶ kWh or less, and maximum AC power-balance residual was 8.80 × 10⁻⁸ kWh or less. The largest difference between a continuous trade and its integer representation was 0.5 mWh. Integer energy and payment identities held for every settled trade. The 280 original N10 rows agreed with their per-pair exports to within 5.69 × 10⁻¹⁴ in the recorded units.

All 40 original session/PV fingerprints and the three recorded configuration hashes matched. The largest session-request and PV differences at corresponding records were both zero. The refreshed runs used a single raw draw per seed and origin wherever active, verified across 1,434 distinct seed–origin combinations.

The original and regenerated stochastic inputs were **not byte-identical**. Among 5,684 intervention/origin observations with an active forecast in both versions, 4 raw scenario hashes and 4,307 structured EV scenario hashes matched. The maximum absolute difference in the separately recorded structured EV expectation was 6.32 × 10⁻¹³ kWh. This scalar comparison cannot demonstrate equality of all scenario vectors. Across the 40 corrected C10 rows the largest absolute changes from archived C10 were 0.413 kWh in three-day grid purchases, USD 0.153 in three-day grid cost and 1.373 kW in peak power. The recorded eligibility outcomes did not change. Avoid attributing the entire difference to the bounds alone.
