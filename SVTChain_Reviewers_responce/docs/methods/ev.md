# EV arrival benchmark

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

This diagnostic measures the first eligible charging slot for each accepted EV session. It does not change the operational forecasts or schedules in C8–C12. The test calendar is synthetic. It uses a January 2019 clock to replay later native source days within each ACN site. Source dates span multiple years and the five sites do not share one observed timeline.

## Source separation

The source loader derives 298 usable sessions from 300 ACN traces. The original per-site holdout keeps the latest 30% of native arrival dates, rounding up to whole days. These 92 test source IDs remain eligible for the original test bootstrap. Source partitioning precedes resampling.

For each site, split the remaining native arrival days in chronological order. Use 180, 30 and 30 as the relative weights for the training, probability calibration and validation blocks. Round the validation and calibration allocations to the nearest whole number of days with at least one for each block. Retain the remainder for training. If one calendar day occurs in different blocks at different sites, reserve it for the later block and set aside the earlier sources on that date. This rule excludes three LIGO records. Each retained native date and session ID belongs to a single block. The code stops if a site lacks all four blocks after this step.

Each historical block samples whole source-day clusters independently, preferring the same weekday and using its own reproducible seed. Sampling with replacement allows repetition within a block. The training pool also supplies the causal lag warmup. A 365-day history contains 125 days for warmup and the subsequent 180, 30 and 30 consecutive 24-hour blocks. All four blocks use the same eligibility rule. Arrival is rounded up and departure down to full quarter-hour boundaries in UTC. Keep sessions with positive duration and sufficient available energy capacity for their observed delivered-energy proxy. The binary target is one if at least one eligible session first becomes available in that logical microgrid and slot. This benchmark does not estimate the arrival of every physical plug-in.

Each model uses only predictors available by the forecast origin. Each origin and target must fall inside the same split. Lagged observations may come from preceding blocks. The final test window retains the same input sessions as the operational study. Class balancing, Platt calibration and validation thresholds are fitted using separate historical stages. The legacy model uses a fixed threshold of 0.5 without calibration. A single model is chosen for each horizon using validation F1, recall, Brier score and deterministic tie breaking. The CSV key `validation_selected_ensemble` is retained for compatibility. Its rows copy the selected component for each horizon without averaging models.

## Rerun results

No native ID or date occurs in more than one retained pool.

| Stage | Native IDs | Native dates | Sampled sessions | Eligible sessions |
|---|---:|---:|---:|---:|
| Training and warmup | 150 | 107 | 2,154 | 1,803 |
| Probability calibration | 25 | 19 | 202 | 146 |
| Threshold and model selection | 28 | 20 | 202 | 140 |
| Test | 92 | 67 | 213 | 154 |
| Set aside | 3 | 3 | 0 | 0 |

All 690,120 test rows across six policies match the previous revision in forecast origin, target timestamp, microgrid, horizon, model key and observed label. The 154 positive test slots each contribute eight positive forecast labels across horizons. This yields 1,232 positive labels among 115,020 observations per policy. The held-out period covers 1–30 January 2019 in the simulated local calendar.

The validation procedure chose balanced logistic regression for the 15-minute horizon and a balanced random forest at 30–120 minutes. Both use Platt calibration.

| Policy | Precision | Recall | F1 | Brier score | Expected calibration error |
|---|---:|---:|---:|---:|---:|
| Fixed 0.5 histogram gradient boosting | 0.4211 | 0.0130 | 0.0252 | 0.010610 | 0.004634 |
| Validation-selected policy | 0.0824 | 0.1502 | 0.1064 | 0.010450 | 0.000951 |
| Balanced histogram gradient boosting | 0.0693 | 0.3166 | 0.1137 | 0.010439 | 0.001015 |

The selected policy detected 185 positive labels and produced 2,059 false positives. The fixed reference detected 16 and produced 22 false positives. The selected policy increased recall and F1 at the cost of precision. Performance varied sharply by site. MG2 and MG3 had no true positives and MG4 had one. Report the higher test F1 of balanced histogram gradient boosting as a comparator result only. No test data were used for policy selection.

| Contrast with fixed reference | Observed change | Paired 95% bootstrap interval |
|---|---:|---:|
| Recall increase | 0.1372 | [0.1085, 0.1651] |
| F1 increase | 0.0812 | [0.0567, 0.1053] |
| Brier reduction | 0.000160 | [−0.000019, 0.000338] |

The Brier interval includes zero. Point changes in this table come from the original test counts. The paired CSV reports the means over bootstrap draws, which can differ slightly. This evidence concerns the arrival diagnostic alone. It does not establish an operational benefit.

## Reproduction

Use the project lockfile with one compute thread. Run from the project root.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u scripts/16_run_ev_event_revision.py --force
python -m pytest -q -rs tests/test_reviewer_ev_event_benchmarks.py
python -u scripts/verify_ev_diagnostic.py
```

The production output is under `results_reviewer_revision/ev_forecasting/`. The logs are `logs/targeted/ev_run.log`, `logs/targeted/ev_tests.log` and `logs/targeted/ev_verify.log`. The manifest covers the generated CSVs, three plots and the LaTeX table. The metadata records the source tree observed during this run in addition to the implementation, entry point, dependency, input and configuration hashes. Changes outside the EV diagnostic may subsequently alter the whole-project source tree hash.

- `ev_event_source_pool.csv` maps original native files and session IDs to assigned blocks including quarantined sources.
- `ev_event_session_lineage.csv` maps each sampled instance to the original source, simulated times, aligned times and eligibility decision. Its training entries include warmup.
- `ev_event_targets.csv` contains the complete timeline including zero-event slots.
- `ev_event_split_audit.csv` lists the first forecast origin, first target, last target and event counts by horizon for each block.
- `ev_event_validation_thresholds.csv` records the selected thresholds, calibration coefficients, and tuning results.
- `ev_event_predictions.csv` contains row-level test predictions. The aggregate, cell, calibration, paired bootstrap and formatted tables use those observations.

The verifier recomputes source separation, eligibility, target counts, forecast timing, threshold labels, calibrated probabilities, selected-policy mapping, confusion metrics, reliability bins, macro scores and day-cluster intervals. Resampling uses daily sums to preserve all microgrids and forecast horizons for each target date, with 1,000 paired draws. A unit test compares the optimized bootstrap to direct repeated-row sampling. Inference remains conditional on this simulation. Different forecast horizons reuse the same underlying target, and repeated source days within the test pool reduce independence.

For the optional before-and-after comparison, pass the original project directory or the archived predictions CSV to `python scripts/compare_ev_cohort.py`. The matching results and both file hashes are in `logs/targeted/ev_test_cohort.log`. The five protocol checks in `logs/targeted/ev_gates.log` assess data separation, selection and reporting integrity. They impose no requirement for a positive effect. The independent verifier reproduced all 240 model, microgrid and horizon cells, six pooled summaries, 29 occupied calibration bins and 15 paired intervals. Maximum absolute differences for the metric tables and paired intervals were below 3 × 10⁻¹⁶.
