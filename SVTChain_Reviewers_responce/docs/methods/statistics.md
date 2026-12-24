# Grid cost, daily peaks and matched inference

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

## Time of use

The archived TSG risk summary formed days and applied prices after conversion to UTC. Each replay now forms days and evaluates the tariff in America/Los_Angeles. From midnight the local price is 0.12 USD/kWh, from 08:00 it is 0.18, from 16:00 it is 0.28 and from 21:00 it returns to 0.12. Timestamps without offsets are rejected. Both newly generated and reused schedules use the same aggregation rule.

Repricing reads 14,400 demand records for each of ten archived schedules, validates the original SHA-256 values, and compares local-day costs with controller totals. All settings have 30 complete days. For the reference weight 0.25, confidence 0.95 and 30 scenarios, the corrected mean, 95th percentile and maximum daily cost are 5.892123, 11.046191 and 12.069260 USD. The largest absolute reconciliation residual across the ten settings is 5.69 × 10⁻¹⁴ USD. This is a correction to the daily risk summary. The original grid bills and chosen schedules are unchanged.

## Peak and paired tests

Aggregate power is the simultaneous sum of all five grid imports within the interval, divided by interval hours. Maximize that sum across the window. A maximum individual site reading answers a different question.

| Comparison of C10 with C4 | Peak change (kW) | Grid cost change (USD) |
|---|---:|---:|
| Main 30-day realization | −1.668003 | +7.633952 |
| Mean of 30 paired normal days | −0.353121 | +0.106046 |
| Mean of ten paired three-day scenarios | −0.839119 | +0.318138 |

The middle row compares daily maxima. The last row compares maxima across each full three-day run and sums the energy costs over those three days. Neither row is derived from the full 30-day realization. The stochastic units come from ten seeds with three consecutive normal days each. They reuse common source pools. They are not 30 independent trials.

The original eight-endpoint paired analysis was reproduced from raw normal rows and checked against Table N11. Two-sided Wilcoxon tests with Holm correction give adjusted p values of 0.298587 for the daily peak and 0.001144 for daily cost. The ten-seed sensitivity considers six varying metrics. The adjusted values are 0.468750 for three-day peak and 0.023438 for total cost. Five seed peaks were lower, one higher and four within 10⁻⁹ kW of equality. The default test uses unrounded values. A separate run zeroes differences of magnitude at most 10⁻⁹ in each endpoint. Both columns are available in `seed_sensitivity.csv`. The peak evidence remains inconclusive. The cost difference points toward higher C10 grid expenditure.

## Commands and products

```bash
python scripts/targeted/reprice_risk.py
python scripts/novelty/12_run_risk_statistics.py --stress-dir results_transaction_authoritative/intermediate/novelty_stress --output results_targeted/statistics/normal_matched_days.csv --units-output results_targeted/statistics/normal_daily_units.csv
python scripts/targeted/verify_statistics.py
```

The current products are in `results_targeted/risk` and `results_targeted/statistics`. The stress comparison is reported separately in `results_targeted/stress`. Restrict comparisons to the appropriate denominator and report feasibility failures before interpreting conditional performance.
