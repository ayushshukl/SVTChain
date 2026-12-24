# Operating limits, settlement and market comparisons

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

All paths below are relative to the project root. Updated tables and figures are in `results_targeted/operating/`. Historical runs remain intact. The results describe synthetic simulation clocks and a balanced feeder model.

## Reproduce the checks

Use the pinned Python environment. The corrected stress traces are inputs to the market replay. To regenerate those traces first, follow [stress.md](stress.md). Recreating the market comparison from the included corrected C9 and C10 outputs requires only the last reporting command.

```bash
python scripts/targeted/extend_ieee33.py
python scripts/targeted/operating_checks.py --part ieee33
python scripts/targeted/operating_checks.py --part nominal
python scripts/targeted/replay_market.py
python scripts/targeted/operating_checks.py --part market
python -m pytest -q tests/test_targeted_operating.py tests/tsg_extension/test_ieee33.py tests/tsg_extension/test_market_roles.py
```

The market replay accepts `--seed` followed by one or more seed IDs. The `historical_market` reporting option reconstructs only the archived comparisons. `operating_checks.py` without arguments regenerates all reports from existing run outputs. Logs have the prefix `logs/targeted/operating`.

## What peaked in the 30-day reference run

For each local 15-minute interval, add grid imports in kWh over all five sites and divide by 0.25 h. The largest of these sums is the coincident peak. The individual peak takes the maximum over each site and interval directly. Both use billed grid imports. Physical slack injection also includes the feeder loss that has not been attributed to trades.

| Metric | C4 | C10 |
| --- | ---: | ---: |
| Coincident peak, kW | 19.590653 | 17.922650 |
| Largest individual site, kW | 10.266880 | 10.266880 |
| Grid import, kWh | 809.356487 | 826.618331 |
| Grid energy cost, tariff units | 169.129748 | 176.763700 |
| Received P2P energy, kWh | 301.867603 | 293.053195 |

The coincident peak fell 8.5143% and grid energy cost rose 4.5137% on this trace. The largest site peak remained unchanged, at MG2. The tariff is 0.18 from 08:00 to 16:00 local time, 0.28 from 16:00 to 21:00 and 0.12 elsewhere. Endpoints on the right are excluded. These are single-run comparisons. The ten-seed analysis is separate.

The calculation reads the original C4 operating rows and C8–C12 interval rows. Reconstructed imports, grid energy cost, aggregate peaks and sent and received energy agree with Table N06 to within 1e-9. `previous_c4_verification.log` is an earlier pinned-environment C4 run used for comparison. No new C4 optimization was needed. In `nominal/`, see `nominal_peaks_and_grid.csv`, `daily_peaks.csv`, `nominal_peaks.png` and `validation.json`.

C9 and C10 have matching pre-market plans in these rows. C10 and digital C12 agree to within 1e-9 on the physical, planned energy and operating quantities checked in `nominal/schedule_equivalence.csv`. Auxiliary probability, confidence and conservative-quantity fields differ on some rows with no active requested energy. Equivalence should be limited to the checked plan and operating quantities.

## Feeder loss and loss allocated to trades

A separate backward/forward sweep recalculated 14,400 base and 14,400 post-screen states of the five-site feeder for C8–C12. The method starts with a 1 p.u. root voltage and iterates branch currents and voltages until the largest complex-voltage update falls below 1e-14 p.u. EV demand uses a 0.95 lagging power factor. Local and exported PV contribute active injection only. The model includes buyer demand in the base case. A P2P receipt reduces the buyer's billed grid quantity while the sale adds seller injection. Each site was checked against the balance of PV, grid and received energy with scheduled EV consumption, sent energy and curtailment.

All reference states passed the original voltage and current limits. Largest deviations from the archived extrema were 7.49e-12 p.u. and 1.88e-8 A. Maximum AC energy-balance error in this tighter independent calculation was below 1.96e-15 kWh per interval. For comparison, the original C10 Gauss–Seidel run recorded a maximum residual of 8.79e-8 kWh and a sum of 7.22e-5 kWh in Table N06. All 12,413 trade records matched settlement rows one-to-one on case, time, trade ID and endpoints. Integer sent energy equalled received plus loss, and buyer payment equalled seller credit plus fee. The expected rounding tolerance is half a milliwatt-hour per independently rounded endpoint.

| C10 loss measurement | kWh |
| --- | ---: |
| Independent sweep, no sales at the same scheduled load | 0.09127149 |
| Independent sweep, approved trades | 0.08248580 |
| Signed change in total feeder loss | −0.00878569 |
| Sum of positive interval increments allocated to trades | 0.00074795 |
| Ledger loss after rounding sent and received energy to integer mWh | 0.00071300 |

The trade rule allocates only positive increments above each interval's base loss. Reductions at other times do not pay a loss credit. Rounding sent and received energy separately gives 713 mWh total ledger loss. This verifies internal accounting under the recorded model. It does not establish meter accuracy. See `nominal/ac_and_settlement.csv` and `nominal/independent_sweep.csv.gz`.

## Completing the historical IEEE 33-bus window

The previous code cut the intended three-day replay at UTC midnight. It covered January 1 at 00:00 through January 3 at 16:00 local time, end excluded. The fix selects complete calendar days in America/Los_Angeles, checks interval continuity, rejects duplicate slots, and ends this replay at January 4, 2019 at 00:00 local time.

Each of the original 4,608 rows was retained after comparing proposed energy with the archived source. Re-solving the largest active proposal in each of three cases and six loads gave 18 matched overlap checks. The largest current difference was below 3e-14 A. These verification rows are excluded from reported counts. The final eight hours contained no proposals. For each of six load multipliers, the 96 additional case-slots had nine distinct vectors of active injections with fixed background reactive demand. All 54 distinct inputs were solved once. Each of the 522 repeated inputs links to its representative solve. No duration is imputed to repeated rows. Historical and current timing samples are kept separate.

| Background multiplier | Base outcome | Case-intervals across C4, C9 and C10 |
| --- | --- | ---: |
| 0.25, 0.40 | Feasible | 1,728 |
| 0.60 | Converged below the voltage floor | 864 |
| 0.80, 1.00, 1.20 | Solver did not converge | 2,592 |
| All six | 288 slots per case and multiplier | 5,184 |

The numerical failures describe the original Gauss–Seidel settings with a 2,000 iteration cap and 1e-10 tolerance. They do not prove physical infeasibility. Last iterates are excluded from operating extrema and violation counts. The original model adds microgrid net active load to mapped buses and retains the scaled IEEE background reactive loads. It does not add a separate reactive EV load in this sweep. The feasible levels needed no back-off. Use [network.md](network.md) for the initially feasible, binding examples and comparison against corrective dispatch.

The `ieee33/` directory contains `original_64h_reclassified.csv`, the merged `ieee33_interval_results.csv`, `ieee33_summary.csv` and `ieee33_summary.png`. It also contains the source patterns, overlap checks, raw additional solver outputs and input hashes. The old last iterates remain in the historical source file.

## C9 versus C10 market ablation

The design contains ten common seeds, seven conditions and three local days per condition. For each original pair, 1,440 site-intervals per case were matched by timestamp and microgrid. Source schedules, scenario identifiers and optimizer status were checked before interpreting the market contrast. The reconstructed summaries matched the original 140 case rows within 1e-8. Each case's reliability, deadline, energy balance, PV limit, network and settlement flags were checked against their constituent metrics. A pair is eligible only if all six gates pass for both cases.

Only the `forecast_error_congestion` condition in this seven-condition design requested altered scheduler bounds. In the original run the requested exchange limit failed to reach the scheduler. The corrected inputs use a 30 kW grid limit, 14 kW exchange limit per site and branch rating scale of 0.05. Both cases use the same risk scheduler, with no feedback from the market to that scheduler. The revised C10 run therefore supplies each seed's pre-market plan and EV sessions. The C9 replay recomputes physical-cap matching, baseline pricing, AC screening and settlement. C10 uses MPC-consistent caps and risk-aware pricing. These changes occur together, so the comparison cannot isolate their individual contributions. C9 has no separately measured optimizer or full-loop timing.

The revised comparison keeps 120 historical case rows and substitutes 20 cases under the corrected bound. Every corrected C9 and C10 pair is checked against the shared schedule, source fingerprints, demand, service and settlement records. The change from the archive also includes any cross-platform numerical differences in the repeated forecasts. Within each corrected pair, both methods see the same pre-market schedule.

The two-sided planning gap sums absolute deviations between sent energy and the sell plan, plus absolute deviations between received energy and the buy plan, across all sites and slots. This measures consistency with the plan. It can count both ends of a trade. A lower gap does not represent energy saved or extra P2P delivery.

Jain's index uses each deficit-positive site's ratio of delivered P2P energy to pre-trade deficit, aggregated over the three days. A zero-delivery run has undefined allocation fairness and is excluded from that mean. The rejection fraction divides proposals with approval at or below 1e-8 kWh by the number proposed. The pooled rate divides the sum rejected by the sum proposed. It weights runs with more proposals more heavily. These summaries are descriptive. Conditions share seeds and the 70 pairs cannot be treated as 70 independent samples.

### Corrected paired outcomes

All 10 revised pairs passed the gates. The maximum difference in the pre-market fields tested was zero across the 70 matched pairs. Each of the 4,810 fresh C9 and C10 settlement records linked to an executed trade, with zero residual in integer energy and money.

| Three-day comparison | Both cases eligible | All pairs, descriptive |
| --- | ---: | ---: |
| Matched pairs | 40 | 70 |
| C9 mean two-sided gap, kWh | 35.124441 | 42.242007 |
| C10 mean two-sided gap, kWh | 25.981619 | 33.675549 |
| Mean change in gap, C10 minus C9, kWh | −9.142823 | −8.566458 |
| Mean change in delivered P2P energy, kWh | −0.00003974 | −0.00002794 |
| Mean change in allocation Jain index | −0.002698 | −0.003969 |
| Pairs with defined allocation fairness | 40 | 60 |
| C9 proposals rejected / proposed | 0 / 9,832 | 2,462 / 17,655 |
| C10 proposals rejected / proposed | 0 / 9,451 | 2,361 / 16,892 |

Twenty excluded pairs failed reliability and deadline checks under the two low-PV, high-EV conditions. Ten outage pairs failed network and conservation checks. These outages account for every rejection. All 2,462 C9 and all 2,361 C10 outage proposals were rejected. The two methods have identical rejection fractions within every pair. The smaller C10 rejection count reflects fewer proposals. Pooled over all 70 pairs, the rates are 13.9451% for C9 and 13.9770% for C10. These data support a smaller planning mismatch, with essentially unchanged delivered energy and slightly lower allocation fairness.

In `market/`, see `market_ablation_summary.csv` for case flags, `market_ablation_paired.csv` for matched contrasts and `market_scopes.csv` for denominators and subsets. The file `change_from_archive_corrected_minus_original.csv` reports the effects of replacing the affected rows. `deficit_shares.csv` contains the site denominators. `schedule_equivalence.csv` and `corrected_settlement_checks.csv` document plan and ledger checks. Each fresh C9 folder links to corrected C10 inputs under `results_targeted/stress/`. Future standard market exports also include achieved limits, gate flags and rejection fractions. Cached summaries missing this evidence are ineligible for reuse.
