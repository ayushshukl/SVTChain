# Matched comparison with a published energy-sharing rule

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

## Question and source

How much does buyer allocation change on the same EV charging schedule? This comparison adapts the dynamic consumption-based allocation of Remy Balegamire and Axel Gautier, [“Pricing and sharing rules for energy communities”](https://doi.org/10.1016/j.jup.2025.101995), *Utilities Policy* 96 (2025), article 101995. [Section 4.2, page 5, Eq. (12)](https://orbi.uliege.be/bitstream/2268/307592/1/2025_Balegamire_Gautier_UP.pdf#page=5) specifies the consumption share. Section 5.2 describes the dynamic 15-minute version.

The paper allocates collective self-consumption for billing. Here its buyer shares determine proposed purchases before the project’s AC screen. Eligible consumption means the remaining charging deficit after local solar use, with or without an MPC quantity cap. The paper’s community pricing, participation constraints, source population and institutional design are outside this experiment. This tests one market component. It cannot rank complete forecasting, optimization or settlement systems.

## Matching and controls

The experiment uses the archived January 1–30, 2019 C10 schedule at its original scale. There are 2880 consecutive local quarter-hours, five microgrids and one scenario with seed 20260812. The script checks that C9 and C10 agree exactly on all 14,400 site-time records across nine fields, including charging, solar availability, pre-trade deficits and surpluses, planned buys and sells, urgency and uncertainty widths. Both archived controls supply their original weighted proposals. The AC and settlement calculations run again for each allocation.

For eligible seller offers s and buyer bids b in one interval, the shared budget is H = min(sum of s, sum of b). With positive total demand, the adapted share for buyer i is H × bᵢ / sum of b. A zero budget yields no proposals. The bilateral implementation visits buyers by descending share, breaking ties by identifier, and fills their allocations from sellers ordered by their common ask and identifier. The project matcher precision excludes transfers at or below 10⁻⁹ kWh. The verification script independently checks each pro-rata allocation to 10⁻⁸ kWh.

Two choices of eligibility separate the effect of the scheduling interface from that of the buyer rule.

- Physical eligibility uses all residual demand and surplus. The weighted control replays the C9 proposals.
- MPC eligibility caps each physical offer or bid by the C10 first-stage sell or buy decision, using the project tolerance of 10⁻⁷ kWh. The weighted control replays the C10 proposals.

Every allocation uses the same native feeder, pre-trade active and reactive loads, buyer demand already embedded in the base, incremental loss allocation, 30 kW site import limit, time-of-use grid tariffs and USD 0.01 charge per delivered kWh. The same exact electrical input vectors reuse AC solutions. Seller injections may change across eligibility settings. Settlement uses derived software meter readings rounded to milliwatt-hours and monetary amounts rounded to microdollars.

The base price is the project’s bounded 80% of the grid tariff. The risk price adds the project’s bounded uncertainty premium. Both price schedules are applied to each set of unchanged deliveries. The underlying allocation does not react to the replayed prices. Grid expenditure plus buyer payment measures procurement from the buyers’ perspective. Grid expenditure plus the network charge excludes transfers to sellers. The two measures answer different questions.

## Findings

All four allocations served 1440.819825 kWh of scheduled charging. All 11,520 electrical screens passed without back-off. The peak sum of site grid imports was 17.922650 kW in every run. Charging service is fixed by design.

| Eligibility | Allocation | Delivered P2P, kWh | Grid, kWh | Allocation Jain index | Buyer payment at base price, USD | Buyer payment at risk price, USD |
|---|---|---:|---:|---:|---:|---:|
| Physical | Weighted | 293.053464 | 826.618062 | 0.896228 | 44.576220 | 45.454566 |
| Physical | Pro rata | 293.053464 | 826.618062 | 0.896513 | 44.576209 | 45.454827 |
| MPC-capped | Weighted | 293.053195 | 826.618331 | 0.897078 | 44.576183 | 45.453114 |
| MPC-capped | Pro rata | 293.053195 | 826.618331 | 0.897065 | 44.576181 | 45.453109 |

At fixed eligibility the two allocations deliver effectively equal total energy. With common seller ordering and the same total quantity, changing buyer shares leaves aggregate seller injections unchanged to numerical precision. The Jain index uses the five ratios of monthly P2P deliveries to monthly physical deficits. Pro rata has a slightly higher index with physical eligibility. Weighted allocation has a slightly higher index with MPC caps. Neither rule consistently dominates.

In 117 physical intervals and five capped intervals, positive supply was below aggregate eligible bids and at least two buyers competed. This diagnostic uses a 10⁻⁷ kWh cutoff. Half the sum of absolute changes in receipts over all site-time pairs was 1.938581 kWh under physical eligibility and 0.040499 kWh after capping. The largest single site-time changes were 0.147046 and 0.015364 kWh respectively. The plot reports monthly net changes in Wh, with a separate vertical scale for each eligibility setting. Monthly aggregation cancels offsetting changes.

On the weighted C10 quantities, risk pricing increased both buyer payments and seller credits by USD 0.876931. The network charge remained USD 2.930676 and grid expenditure remained USD 176.763700. Small fee differences between allocation rules arise from per-trade rounding. These results describe a single replay window and provide no statistical evidence for a population-wide improvement.

## Reproduction and checks

Run from the project root with the pinned environment.

```bash
python scripts/targeted/comparator.py
python scripts/targeted/comparator_check.py
python -m pytest -q tests/test_targeted_comparator.py
```

The files are in `results_targeted/comparator`. The three compressed tables contain 11,520 interval screens, 57,600 site records and 10,066 trades with both sets of settlement fields. `summary.csv` contains eight rule and price combinations. `site_totals.csv`, `shifts.csv` and `coverage.pdf` show the distributional changes. `archive_checks.csv` compares 15 quantities per control with the original C9 and C10 metrics. The largest absolute discrepancy was below 2.28 × 10⁻¹³. The verifier checks energy conservation, eligibility, thermal and voltage limits, AC residuals, integer payments and fee identities. `metadata.json` and `checks.json` record input and output digests. Logs are in `logs/targeted/comparator_*.log`.
