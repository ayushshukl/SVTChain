# Curation record

## Included

- Complete `src/objective3/` research implementation.
- All 30 experimental configuration files.
- Relevant experiment/reporting scripts and focused tests.
- Dependency pins, Solidity contract, and reference MQTT/IPFS/Besu configuration.
- Final highlighted manuscript and experimental supplement.
- Parameter rationale, methods notes, data-access inventory, and manuscript/code crosswalk.
- Compact CSV/JSON summaries supporting manuscript Tables III-XII and the Comment 7 sensitivity/reproducibility claims.
- Package-specific SHA-256 manifest and verifier.

## Intentionally excluded

| Excluded material | Reason |
|---|---|
| `results_transaction_authoritative/` | Approximately 1.73 GB of transaction-level and intermediate evidence; not needed to inspect implementation or exact configs |
| Most of `results_targeted/` | Approximately 757 MB of raw/generated traces; only compact current summaries are retained |
| Most of `results_tsg_extension/` | Approximately 707 MB; only the compact scalability summary is retained |
| Most of `results/` | Approximately 473 MB of earlier/prepared outputs; not the current focused evidence |
| Most of `results_reviewer_revision/` | Approximately 207 MB; only compact reviewer-facing tables and metadata are retained |
| Raw ACN/NSRDB data | Third-party data and provider-term boundary; restoration paths and original hashes are documented |
| `archive/`, historical logs, caches, temporary PDF renders | Historical, duplicate, or generated material outside Comment 7 |
| `ev_event_predictions.csv` | Approximately 151 MB of row-level R2.2 predictions; aggregate and per-site/horizon evidence is retained |
| Historical package builders, full-archive verifiers, and tests tied to omitted intermediates | They require omitted files and would be misleading entry points in a compact archive |
| Credentials, private keys, live blockchain state | Security boundary; none are required for offline code/configuration inspection |

The original working archive was not deleted or rewritten. This is a separate submission copy.
