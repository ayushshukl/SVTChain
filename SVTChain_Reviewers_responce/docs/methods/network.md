# Network screening, procurement and EV service

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

## Scope

This study reuses the supplied C10 physical states and proposed trades. It changes the AC screening precision, cost definition and grid availability in the reviewer experiments. It leaves the C10 controller and its historical decisions unchanged. The results are software experiments with balanced radial feeders.

Run from the project root with the pinned dependencies.

```bash
python scripts/14_run_network_optimality_revision.py
python scripts/14b_network_service.py
python scripts/14c_verify_network.py
python -m pytest -q tests/test_reviewer_network_optimality.py
```

Logs for these commands are in `logs/targeted/network_*`. The first command writes the six-case comparison to `results_reviewer_revision/network`. The second adds the chronological comparison to `results_targeted/network`. The third reads both sets and writes independent electrical comparisons to `results_targeted/network/verification`.

## Six matched binding cases

The fixed C10 interval at 11:15 local time on 26 January 2019 has four positive seller proposals to MG1. Its load, local PV and trade amounts are scaled by 100. Proposal fractions are 40%, 70% and 100% on each of the synthetic five-microgrid feeder plus its slack bus and the IEEE 33-bus system with a background load scale of 0.25. The branch ratings are configured stress parameters. Six results share one source state.

The squared current loss of each branch is computed from the solved AC state. Only the positive increment over the same scheduled load without sales is allocated to sellers. The pre-trade state includes the buyer demand, so an accepted trade adds seller generation only. A trade never adds a second copy of buyer demand.

The solver stops when the largest absolute change in any complex bus voltage falls to 1e-12 p.u. or below. The relaxation factors are 1.1 and 1.6, with iteration caps of 800 and 5000 respectively. The search subtracts 0.001 A from every physical branch rating and reserves 0.000001 p.u. at both voltage limits. Reported violations are counted against the original ratings. Both zero-trade and full proposed states must converge. An unsolved state cannot qualify as a binding example. A separate backward/forward sweep checks each solution against the original limits. The energy-balance threshold is 0.00001 kWh.

The common policy uses the feasible factor found by bisection, with a factor tolerance of 0.00001. Its search does not certify global maximality. The corrective policy considers four seller orderings and the common candidate. Both dispatches are evaluated using

```
procurement USD = grid import kWh × local grid rate
                + sum(delivered trade kWh × (seller rate + 0.01 USD/kWh))
cost penalty % = 100 × (common cost / corrective cost − 1).
```

This is a continuous procurement objective before settlement rounding. The corrective policy minimizes it over the feasible candidates found. The energy-only columns remove the fee while holding both decisions fixed. The buyer network charge applies to delivered quantities. The comparison cannot establish a global AC-OPF optimum. A 30 kW per-site grid cap is multiplied by the same aggregation factor as demand. The script checks each site's replacement draw separately and stops if the target cannot be met. The ordinary 3000 kW cap is slack in this six-case block. The following experiment probes the case in which grid headroom runs out.

## Chronological capped-grid comparison

The replay selects the complete block from 22:15 on 25 January to 19:15 on 26 January local standard time, with the end excluded. The block has 84 quarter-hour intervals. It contains seven eligible source sessions, including the overnight session. Each scaled cohort represents 100 identical copies of a single aligned source session. These cohorts do not constitute 700 independent observations.

The original site-specific holdout, seed 20260812, calendar bootstrap and arrival-ceiling/departure-floor rule regenerate the session block. The saved aggregate C10 schedule at each microgrid is split in earliest-departure order within the available charger limits. This gives one reproducible decomposition of each aggregate schedule. Original individual C10 decision records are unavailable. The code checks that this baseline decomposition matches all seven demands by departure.

The same charging targets and submitted trade quantities are used initially. At each subsequent step a cohort may catch up only on previously deferred energy, up to its remaining demand and charger limit. An earlier departure takes priority for the available service. Remaining demand and deferred service are updated after every interval. If the allocated energy is insufficient at departure, the residual is recorded as unmet and never shifted past that deadline.

A six-interval event runs from 11:15 until 12:45. Branch ratings outside the event remain 300 A. Within the event the derated feeder uses 16, 14, 12 and 11 A for L12, L23, L34 and L45. This synthetic derating challenges export transfers while retaining AC feasibility of the scheduled states before trade. It differs from the more severe one-interval derating in the six-case comparison. The branch search reserves 0.05 A for load changes during recourse. Final service is checked with a minimum margin of 0.001 A. AC feasibility of the zero-sale state refers to voltages and current ratings. The contractual grid-purchase cap is checked separately during service.

MG1 import caps of 3000, 420, 330 and 260 kW represent an unrestricted reference within this block and increasing grid constraints. Dividing by 100 gives the dispatch-equivalent caps of 30, 4.2, 3.3 and 2.6 kW. Other sites retain 3000 kW. The standard feeder also runs these cap settings to reveal whether the contract alone causes a service loss. The 12 runs consist of four standard cases and four derated cases per screened policy. Corrective search is used only when the complete proposal is rejected by the electrical screen.

After screening, accepted seller quantities are held fixed. The code reconciles capped grid draw and delivered quantities with the revised physical EV load, its lagging reactive power and AC losses until the charging change is below 1e-9 kWh. It stops on a physical violation, inconsistent site balance, oversupply, or nonconvergence. Procurement outcomes with missed service are diagnostic. Comparing lower cost at unequal service as an economic improvement is invalid. The experiment measures the sensitivity of recourse to grid caps while holding offers fixed.

## Reproduction records

- `configs/reviewer_revision_network.yaml` and `configs/targeted_network_service.yaml` contain every stress limit and checked time window.
- `results_reviewer_revision/network/network_optimality_raw.csv` includes minimum thermal margin, per-site grid draw, incremental and full losses, network fee and numerical residual for both methods. `network_optimality_summary.csv` includes fee-inclusive and energy-only cost differences.
- `results_targeted/network/intervals.csv` holds scheduled, targeted and served energy, binding flags, base and final AC checks and cost components. `sites.csv`, `trades.csv`, `session_steps.csv` and `departures.csv` give the reconciliation detail.
- `scripts/14c_verify_network.py` checks input and result digests, an independent radial backward/forward solution, site and trade conservation, cap enforcement, fee calculations, EV time windows, charger limits, residual updates and deadline outcomes. The sweep uses the supplied branch parameters but solves the network independently of the Gauss–Seidel implementation.

## Findings

### One source interval on two feeders

Every zero-sale state was feasible. Each full proposal exceeded a physical current limit. Both methods met the charging target and all final electrical limits in all six comparisons. The largest absolute power-balance residual integrated over one interval was 2.533 × 10⁻⁷ kWh or less. The fee-inclusive common-policy penalty ranged from 0.168% to 6.000%. A solver trial at a relaxation factor of 1.8 on IEEE 33 failed to converge and was rejected before scoring. The reported IEEE 33 results all use 1.6.

| Feeder | Offer | Common received, kWh | Corrective received, kWh | Common cost, USD | Corrective cost, USD | Penalty including fee | Penalty excluding fee at fixed decisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Five MG plus slack | 40% | 69.567 | 71.977 | 32.185 | 32.132 | 0.168% | 0.248% |
| Five MG plus slack | 70% | 69.567 | 90.150 | 32.185 | 31.722 | 1.461% | 2.171% |
| Five MG plus slack | 100% | 69.567 | 95.107 | 32.185 | 31.604 | 1.839% | 2.730% |
| IEEE 33 | 40% | 65.574 | 73.057 | 32.274 | 32.107 | 0.518% | 0.769% |
| IEEE 33 | 70% | 65.574 | 117.956 | 32.274 | 31.109 | 3.744% | 5.641% |
| IEEE 33 | 100% | 65.574 | 147.467 | 32.274 | 30.447 | 6.000% | 9.132% |

### Consecutive intervals and deadlines

The 12 runs each begin with 6715.525 kWh of requested energy. On each derated run, four of the six event intervals required trade reductions. No reductions occurred on the standard feeder. All 1008 chronological post-dispatch states passed the electrical screen. They represent repeated counterfactual runs of one window.

| MG1 event cap, kW | Unmet on standard feeder, kWh | Unmet with derating and common back-off, kWh | Unmet with derating and corrective search, kWh | Intervals at cap, standard / common / corrective |
|---:|---:|---:|---:|---:|
| 3000 | 0 | 0 | 0 | 0 / 0 / 0 |
| 420 | 0 | 0 | 0 | 0 / 1 / 1 |
| 330 | 0 | 5.559 | 5.581 | 2 / 3 / 3 |
| 260 | 11.518 | 65.548 | 70.066 | 2 / 4 / 4 |

An example of recovery occurs on the derated feeder at 420 kW. Common back-off defers 6.541 kWh from cohort MG1-S000052 at 11:15. The cohort reaches its charging limit at each of the next three steps and catches up at 12:15, before its 12:45 departure. The derated common and corrective policies then meet all deadlines at costs of USD 976.070 and USD 975.569 respectively.

At 330 kW the standard case recovers, while both derated cases miss one deadline. At 260 kW even the standard feeder misses one deadline. Every positive deficit arose in the same one of seven cohorts, MG1-S000052, at 12:45 local time. The corrective policy chooses the least expensive candidate before capped-grid service is reconciled. It can deliver more energy across the full window and still leave more unmet at the critical departure. The service outcome depends on the time of the trades and the available import and charger capacity. These cases do not establish a general service guarantee.


### Independent calculation

The radial sweep confirmed a minimum current headroom of 0.0010088 A for the 12 final single-interval states and 0.0500012 A for the 1008 chronological final states. In the single-interval block the maximum absolute differences in peak current, voltage extrema and loss were below 5.02 × 10⁻⁸ A, 1.88 × 10⁻¹¹ p.u. and 1.00 × 10⁻⁸ kWh. The corresponding chronological differences were below 1.86 × 10⁻⁸ A, 7.45 × 10⁻¹² p.u. and 2.64 × 10⁻⁹ kWh. Verification covered 5040 site records, 1500 charging steps, 84 departures and 1140 trade rows across the 12 chronological runs.
