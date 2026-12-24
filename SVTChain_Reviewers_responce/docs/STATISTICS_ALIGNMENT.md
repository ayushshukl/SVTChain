# Manuscript statistics and conclusion alignment

This note records the interpretation checks most relevant to Reviewer 2, Comment 7. The compact numerical files are indexed in `EVIDENCE_INDEX.csv`.

| Manuscript result | Compact evidence | Required interpretation |
|---|---|---|
| Rare EV-arrival benchmark, Table III | `results_reviewer_revision/ev_forecasting/ev_event_metrics_aggregate.csv`, `Table_R2_EV_event_benchmarks.csv`, per-microgrid/horizon metrics | The selected model improves recall/F1 over the fixed-threshold legacy HGB but remains a difficult rare-event diagnostic. It does not change operational schedules. |
| Nominal C10 versus C4 peak/cost result | `results_targeted/operating/nominal/nominal_peaks_and_grid.csv` | The 8.51% coincident aggregate peak reduction and 4.51% grid-energy cost increase are nominal matched-case values. |
| Daily and seed inference | `results_targeted/statistics/normal_matched_days.csv`, `normal_daily_units.csv`, `normal_seed_deltas.csv`, `seed_sensitivity.csv` | The cost increase is statistically supported; a consistent aggregate-peak reduction is not. The conclusion must not describe the 8.51% value as a robust or universal effect. |
| Corrected stress pairs | `results_targeted/stress/C10_minus_C4_pairs.csv`, `C10_minus_C4_by_condition.csv`, verification files | Eligibility and diagnostic failures are separated. Results do not support universal peak reduction or service preservation. |
| Market allocation | `results_targeted/comparator/summary.csv`, `results_targeted/operating/market/market_ablation_paired.csv` | The market layer primarily improves scheduler-to-market consistency; it does not establish uniform fairness superiority. |
| Binding-network validation | `results_reviewer_revision/network/network_optimality_summary.csv`, raw/trade summaries | All reported binding cases start from feasible base states. Common back-off is compared with a finite corrective search, not a certified global AC-OPF optimum. |
| Chronological service limits | `results_targeted/network/summary.csv` | Final AC feasibility can coexist with EV-energy shortfall when grid replacement is capped. Network feasibility is not an EV-service guarantee. |
| IEEE 33-bus loading sweep | `results_targeted/operating/ieee33/status_counts.csv` | Converged violations and nonconvergent cases are reported separately; nonconvergence is not proof of physical infeasibility. |
| Native-time replays | January and October compact case metrics; October daily CSV/figure | These are time-aligned public-data replays, not a co-metered physical installation or HIL experiment. |
| IoT/audit evidence | `results_targeted/delivery/ledger_by_case.csv`, batch checks, gas summary | Recorded software-service execution and offline replay establish digital trace consistency, not independent physical accuracy. |
| Communication and meter disturbances | Fault, receipt, meter and proof summaries in `results_targeted/delivery/` | Virtual timing and emulator-referenced acceptance must not be described as field latency, calibrated-meter performance, or live outage resilience. |

The abstract, Results section, Limitations section, and Conclusion in the separately submitted highlighted manuscript follow these distinctions. The supplementary material is bundled; the manuscript itself is submitted separately.
