# Manuscript-to-code crosswalk

This crosswalk covers the final highlighted manuscript in `manuscript/IOT_FINAL_REVISION_2026.pdf`.

| Manuscript location | Implemented concept | Primary code | Configuration / evidence |
|---|---|---|---|
| Eqs. (1)-(4), pp. 2-3 | Causal policy, EV state, physical surplus/deficit, site energy balance | `src/objective3/scheduling/state.py`, `receding_horizon.py`, `src/objective3/settlement/accounting.py` | `configs/base.yaml`, `configs/scheduler.yaml` |
| Eqs. (5)-(8), pp. 4 | Delivered energy, payment, AC state/limits, physical and allocable losses | `src/objective3/settlement/delivered_energy.py`, `src/objective3/network/gauss_seidel.py`, `losses.py` | `configs/network.yaml`, `configs/blockchain.yaml` |
| Eqs. (9)-(13), pp. 4-5 | Quantile forecasts, split-conformal calibration, joint PV-EV scenarios | `src/objective3/forecasting/probabilistic.py`, `structured_ev.py`, `structured_ev_demand.py`, `src/objective3/uncertainty/conformal.py`, `scenario_generator.py` | `configs/probabilistic_forecasting.yaml`; `results_targeted/reference/intermediate/probabilistic_coverage.csv` |
| Rare-arrival diagnostic, p. 5 and Table III | Class imbalance, alternative models/thresholds, calibration by site and horizon | `src/objective3/reviewer_revision/ev_event_benchmarks.py`, `scripts/16_run_ev_event_revision.py`, `scripts/verify_ev_diagnostic.py` | `configs/reviewer_revision_ev.yaml`; `results_reviewer_revision/ev_forecasting/` compact tables |
| Eqs. (14)-(28), pp. 5-6 | Scenario-CVaR receding-horizon control and common first-stage decision | `src/objective3/scheduling/risk_optimizer.py`, `receding_horizon.py`, `terminal_feasibility.py` | `configs/risk_scheduler.yaml`, `configs/scenarios.yaml`; `results_targeted/risk/risk_pareto_summary.csv` |
| Eqs. (29)-(37), p. 6 | Executable offers/bids, priority allocation, uncertainty-aware pricing | `src/objective3/market/mpc_consistent.py`, `matching.py`, `pricing.py`, `confidence_roles.py`, `fairness.py` | `configs/market.yaml`, `configs/risk_market.yaml`; `results_targeted/operating/market/market_ablation_paired.csv` |
| Eqs. (38)-(43), p. 6 | AC screening, proportional back-off, corrective comparison, grid replacement, EV-service reconciliation | `src/objective3/network/screening.py`, `backoff.py`, `gauss_seidel.py`, `losses.py`, `src/objective3/reviewer_revision/network_optimality.py`, `network_service.py` | `configs/reviewer_revision_network.yaml`, `configs/targeted_network_service.yaml`; compact network summaries |
| Eqs. (44)-(46), pp. 7 | Pre/post-delivery commitments, canonical hashing, meter acceptance | `src/objective3/blockchain/`, `src/objective3/iot/`, `src/objective3/settlement/`, `src/objective3/reviewer_revision/iot_meter_robustness.py` | `configs/iot.yaml`, `configs/blockchain.yaml`, `configs/reviewer_revision_iot_meter.yaml`; compact delivery evidence |
| Algorithm 1, p. 7 | End-to-end interval execution and dual-phase audit | `src/objective3/iot/closed_loop.py`, `src/objective3/novelty_experiments.py`, `scripts/08_run_iot_testbed.py`, `scripts/10_run_blockchain.py` | `contracts/ForecastTradeAudit.sol`, `docker/` reference configuration |
| Table II, p. 8 | Principal experimental settings and evaluation roles | All `configs/`, `requirements.lock`, `pyproject.toml` | `docs/reviewer_package/parameter_rationale.md` |
| Tables III-XII, pp. 9-12 | Classifier, operational, statistical, market, network, native replay, IoT, fault/meter and audit-receipt results | Relevant `scripts/targeted/`, `scripts/tsg_extension/`, and reviewer-revision modules | `docs/EVIDENCE_INDEX.csv`, `docs/STATISTICS_ALIGNMENT.md` |

## Unit and definition checks

- Power is in kW; interval energy is in kWh. The main interval is 0.25 h and the October native replay is 0.5 h.
- Voltage is per unit and branch current is in amperes.
- Proposed, network-approved, seller-sent, buyer-delivered, and accepted meter energy are distinct quantities.
- The ledger identity uses integer mWh, where 1 mWh equals `1e-6` kWh.
- Coincident aggregate grid peak is distinct from the largest individual-site import.
- Network feasibility is distinct from EV-service feasibility, and load-flow nonconvergence is not described as a proof of infeasibility.
- The forecast configuration stores an additional asymmetric-weight parameter of 2.0. The code applies `1 + 2.0`, yielding the manuscript's total factor of 3.0 for PV overprediction or EV underprediction.
