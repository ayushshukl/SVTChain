# Implementation and reproducibility

Companion to SVTChain (IoT-75114-2026).

## Implementation and settings

- [Manuscript-to-code crosswalk](MANUSCRIPT_CODE_CROSSWALK.md): Sections III–IV, Algorithm 1, equations and implementation modules for forecasting, scenario-CVaR scheduling, MPC-consistent trading, AC screening, settlement and dual-phase audit.
- [Parameter rationale](docs/reproducibility/parameter_rationale.md): Table II settings, assumptions, units and risk sensitivity, including a 15-min sampling interval, eight-step horizon, 30 scenarios, CVaR confidence 0.95 and risk weight 0.25. These are reference settings, not universal optima.
- [Evidence index](docs/EVIDENCE_INDEX.csv): saved numerical evidence and corresponding source or configuration for 27 manuscript items.
- [Statistical interpretation](docs/STATISTICS_ALIGNMENT.md): distinction between nominal 8.51% coincident-peak reduction and paired inference supporting higher grid-energy cost but not a consistently lower peak.
- [Experimental supplement](supplement/SVTChain_Experimental_Evidence_Supplement.pdf): additional numerical tables and methodological evidence; the LaTeX source and vector replay figure are included.

## Distribution and reproduction

The research implementation, exact configurations, experiment scripts, tests, dependency specification, Solidity contract and reference MQTT/IPFS/Besu service configurations are included. The compact distribution does not contain raw third-party datasets or every intermediate result. Consult [data access](DATA_ACCESS.md), [distribution scope](INCLUDED_AND_EXCLUDED.md) and [release verification](docs/PACKAGE_VERIFICATION.md). Verify the distributed bytes using `python verify_package.py` before modifying the tree.

Repository: <https://github.com/ayushshukl/SVTChain>.
