# SVTChain - focused package for Reviewer 2, Comment 7

This archive accompanies manuscript **IoT-75114-2026** and is intentionally limited to the material requested in Reviewer 2's final comment: implementation detail, parameter justification, accessible code/configurations, and evidence that the reported statistics are interpreted consistently.

The full 4.1 GB working archive is not required for that request. This focused copy contains the complete `objective3` implementation, exact configuration files, relevant experiment entry points, focused tests, the highlighted manuscript, the experimental supplement, and compact evidence summaries. Raw bulk datasets, interval-level result archives, duplicate historical outputs, credentials, and temporary files are excluded.

## Start here

1. Read [REVIEWER2_COMMENT7_RESPONSE.md](REVIEWER2_COMMENT7_RESPONSE.md).
2. Use [MANUSCRIPT_CODE_CROSSWALK.md](MANUSCRIPT_CODE_CROSSWALK.md) to move from equations and Algorithm 1 to the implementation.
3. Read [docs/reviewer_package/parameter_rationale.md](docs/reviewer_package/parameter_rationale.md) for parameter roles, justification, sensitivity evidence, and limitations.
4. Use [docs/EVIDENCE_INDEX.csv](docs/EVIDENCE_INDEX.csv) and [docs/STATISTICS_ALIGNMENT.md](docs/STATISTICS_ALIGNMENT.md) to locate the compact saved evidence.
5. Verify archive integrity before running anything:

   ```bash
   python verify_package.py
   ```

The revised manuscript uses blue text to identify revisions. The main implementation and configuration additions relevant to Comment 7 are on manuscript pages 4-8; the archive statement and limitations are on page 13.

## Package map

| Path | Purpose |
|---|---|
| `manuscript/` | Final highlighted 14-page manuscript supplied by the authors |
| `supplement/` | Experimental evidence supplement, source, and publication-readable replay figure |
| `src/objective3/` | Forecasting, uncertainty, CVaR scheduling, market, network, IoT, settlement, blockchain, audit, and evaluation implementation |
| `configs/` | Exact reference, reviewer-revision, stress, sensitivity, and scalability settings |
| `scripts/` | Relevant experiment and reporting entry points; obsolete package-building/archive-check scripts are omitted |
| `tests/` | Focused scientific and invariant tests for the included implementation |
| `contracts/`, `docker/` | Solidity audit contract and reference MQTT/IPFS/Besu development configuration |
| `results_*` | Only compact evidence summaries referenced by the manuscript and evidence index |
| `docs/` | Parameter rationale, methods, evidence map, data-access boundary, and verification record |
| `MANIFEST.sha256` | SHA-256 digest of every delivered file other than the manifest itself |

## Environment

The archived scientific environment used Python 3.12.16. Create the environment outside this folder so the integrity manifest remains unchanged.

```bash
python3.12 -m venv ../svtchain-review-env
source ../svtchain-review-env/bin/activate
python -m pip install -r requirements.lock
export PYTHONPATH="$PWD/src"
```

On Windows PowerShell:

```powershell
py -3.12 -m venv ..\svtchain-review-env
..\svtchain-review-env\Scripts\Activate.ps1
python -m pip install -r requirements.lock
$env:PYTHONPATH = "$PWD\src"
```

A focused, data-independent check can then be run with:

```bash
python -m pytest -q \
  tests/test_novelty_probabilistic.py \
  tests/test_novelty_risk_optimizer.py \
  tests/test_novelty_market.py \
  tests/test_energy_conservation.py \
  tests/test_voltage_limits.py \
  tests/test_settlement_balance.py \
  tests/test_mqtt_schema.py \
  tests/test_canonical_hash.py \
  tests/test_merkle_proof.py
```

The historical full archive reported 291 passed and 5 skipped. That historical total is not presented as a fresh test run of this compact package. In the compact copy, 25 data-independent core tests and 16 reviewer-specific tests passed. Tests that require omitted transaction-authoritative intermediates are not included. See `docs/COMPACT_TEST_RESULTS.txt`.

## Reproduction boundary

This archive is designed for implementation inspection, parameter traceability, and verification of compact reported summaries. It is not a claim that every multi-gigabyte experiment can be rerun without restoring the exact inputs and intermediate records.

- Dataset acquisition paths, original sizes, and hashes are documented in [DATA_ACCESS.md](DATA_ACCESS.md) and `docs/reviewer_package/original_full_package_dataset_access.csv`.
- Raw ACN and NSRDB inputs are not redistributed here. Restore them under the documented paths only when provider and journal terms permit.
- Some long-running scripts require those restored inputs or omitted transaction-authoritative intermediate records.
- MQTT/IPFS/Besu files are reference development configuration. No private keys are supplied. A live replay requires fresh non-production keys and locally configured services.
- The saved communication-fault and meter studies use virtual or emulated conditions; they do not establish field latency, meter calibration, or hardware-in-the-loop validation.

No software license was present in the supplied project. This archive is prepared for confidential peer-review inspection; see [SHARING_NOTICE.md](SHARING_NOTICE.md) before any public deposit or redistribution.

## Submission use

Upload the ZIP as the code/configuration supplement for Comment 7 and upload the highlighted manuscript through the journal's manuscript channel. If the editor requires a public repository or archival DOI, the authors must additionally deposit this same verified archive and add the stable URL/DOI to the response; no public URL or DOI was present in the supplied project.

See [INCLUDED_AND_EXCLUDED.md](INCLUDED_AND_EXCLUDED.md) for the exact curation policy.
