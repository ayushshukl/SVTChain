# Response to Reviewer 2, Comment 7

## Reviewer request

Reviewer 2 requested sufficient implementation detail, justified parameters, accessible code or experimental configurations, and checks of notation, variable definitions, figure readability, and consistency between statistics and conclusions.

## Response

We thank the reviewer for this request. We revised the manuscript and prepared this focused supporting archive as follows.

1. **Implementation detail.** Sections III-IV now define the causal information boundary, physical and settlement quantities, scenario construction, scenario-CVaR receding-horizon control, MPC-consistent P2P trading, AC screening, loss reconciliation, IoT execution, and dual-phase audit. Algorithm 1 gives the interval-level execution sequence. The implementation corresponding to each equation group is listed in `MANUSCRIPT_CODE_CROSSWALK.md`.

2. **Parameter justification.** Manuscript Table II reports the principal experimental configuration. `docs/reviewer_package/parameter_rationale.md` explains each setting's functional role, the evidence available for it, and where it remains a fixed experimental design choice rather than a demonstrated optimum. Risk sensitivities for CVaR confidence, risk weight, and scenario count are included as compact evidence.

3. **Accessible code and configurations.** The archive provides the complete `src/objective3/` implementation, all exact `configs/`, relevant experiment scripts, dependency pins, the Solidity audit contract, reference service configuration, and focused tests. A SHA-256 manifest and `verify_package.py` allow integrity checking.

4. **Notation and variable definitions.** The revised manuscript defines indices, units, proposed/approved/sent/delivered energy, physical and allocated losses, power-versus-energy quantities, first-stage versus scenario decisions, and coincident versus individual grid peaks. The crosswalk links these definitions to their implementation.

5. **Figure readability.** The supplied 14-page highlighted manuscript was rendered and visually checked page by page. The revised equations, Table II, Algorithm 1, result tables, and figures are legible at full-page review resolution. The October replay figure is also supplied as a vector PDF in `supplement/figures/`. The highlighted manuscript itself is submitted separately.

6. **Statistics and conclusions.** `docs/STATISTICS_ALIGNMENT.md` maps the main manuscript claims to compact saved evidence. The conclusion now distinguishes the nominal 8.51% coincident-peak reduction from statistical inference: the cost increase is supported, whereas a consistent peak reduction is not. It also distinguishes digital replay from physical accuracy and leaves calibrated-meter, hardware-in-the-loop, and field validation as future work.

## Scope of this archive

The reviewer did not request the complete development repository or all raw interval traces. We therefore excluded multi-gigabyte historical and duplicate results while retaining the implementation, exact settings, concise evidence, data provenance and the verified experimental supplement. The manuscript and full point-by-point response are submitted separately. Raw third-party data are not publicly bundled. The full original archive remains unchanged with the authors.

## Release integrity

The current package manifest supersedes the old focused layout. Canonical reviewer-result paths have been restored; the 15 former public paths remain as byte-identical compatibility mirrors. All 291 original public scientific files match the complete private archive, and the current package has its own SHA-256 verification. The historical full archive, historical test log, and current package checks are distinct. See `docs/PACKAGE_VERIFICATION.md` and `DATA_ACCESS.md`.
