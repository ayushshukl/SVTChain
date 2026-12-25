# SVTChain: reproducibility and implementation package

Companion to IEEE Internet of Things Journal manuscript **IoT-75114-2026**,
*SVTChain: IoT-Enabled Risk-Aware Peer-to-Peer Energy Trading and Auditable Delivered-Energy Settlement for EV–PV Microgrids*.

This focused repository supports implementation inspection, parameter traceability and verification of the
saved experimental summaries. It complements, but is not a replacement for, the journal-submitted
manuscript or the complete research archive. Manuscripts and editorial correspondence are distributed separately; raw third-party datasets are not redistributed.

Repository: <https://github.com/ayushshukl/SVTChain>. Repository package folder:
`SVTChain/`. All paths below are relative to this folder.

## Start here

1. [Implementation and reproducibility guide](IMPLEMENTATION_AND_REPRODUCIBILITY.md)
2. [Manuscript-to-code crosswalk](MANUSCRIPT_CODE_CROSSWALK.md)
3. [Parameter rationale](docs/reproducibility/parameter_rationale.md)
4. [Evidence index](docs/EVIDENCE_INDEX.csv) and [statistical interpretation](docs/STATISTICS_ALIGNMENT.md)
5. [Experimental supplement (PDF)](supplement/SVTChain_Experimental_Evidence_Supplement.pdf) and
   [LaTeX source](supplement/SVTChain_Experimental_Evidence_Supplement.tex)
6. [Data access and exact restoration paths](DATA_ACCESS.md), [curation boundary](INCLUDED_AND_EXCLUDED.md),
   and [sharing notice](SHARING_NOTICE.md).
7. [Release verification scope](docs/PACKAGE_VERIFICATION.md)

## Verify before use

Open a terminal in this directory, before restoring datasets, running experiments, or generating
new outputs. The manifest check uses only Python's standard library.

```bash
python verify_package.py
```

The verifier compares all distributed files (except the manifest itself and Git/runtime cache metadata)
with the SHA-256 manifest. It must exit with status 0 and report PASS.
Do not regenerate the manifest simply to conceal a mismatch. Verify the ZIP before modifying its
contents. Git line-ending conversion is disabled for tracked files using `.gitattributes` to retain
the released bytes on checkout.

## Package map

| Location | Purpose |
|---|---|
| `src/objective3/` | Research implementation: forecasting, uncertainty, scenario-CVaR control, market, AC screening, IoT, settlement and audit |
| `configs/` | Exact 30 reference/experimental configuration files |
| `scripts/`, `tests/` | Experiment entry points, reports and focused tests |
| `requirements.lock`, `pyproject.toml` | Archived dependency specification |
| `contracts/`, `docker/` | Solidity contract and reference MQTT/IPFS/Besu services |
| `results_validation/` | Canonical saved experimental validation summaries that match the paths in the code and supplement |
| `results/` | Byte-identical compatibility mirrors of the 15 canonical experimental validation files; retains compatibility locations for older analyses |
| `results_targeted/`, `results_tsg_extension/` | Compact saved operational, statistical, network, audit and scalability evidence |
| `supplement/` | Verified experimental supplement, LaTeX source and October replay figure in PDF and PNG |
| `datasets/` | Four acquisition/provenance support files only; no raw source datasets |
| `docs/` | Methods, evidence index, parameter rationale, archival provenance and verification record |
| `MANIFEST.sha256`, `verify_package.py` | Current release file inventory and SHA-256 verifier |

The 15 mirrors are the same files, not new results or repeated runs. Their mapping and digests are
listed in [the compatibility map](docs/reproducibility/result_path_compatibility.csv).
The canonical directory and `results/` must not be counted as separate experimental samples.
Use a separate working copy to rerun code, because scripts may create or overwrite outputs in
`results/` or other result directories.

## Environment and focused checks

The archived scientific environment used Python 3.12.16. The dependency file lists the
original executable research environment pins; an archived read-only verification used
the versions explicitly listed in [its transcript](docs/reproducibility/historical_results_verification.log).
These are historical records, not a new environment validation. Create the virtual environment
outside this directory and use the original pinned dependencies where available.

```bash
python3.12 -m venv ../svtchain-env
source ../svtchain-env/bin/activate
python -m pip install -r requirements.lock
export PYTHONPATH="$PWD/src"
```

On Windows PowerShell:

```powershell
py -3.12 -m venv ..\svtchain-env
..\svtchain-env\Scripts\Activate.ps1
python -m pip install -r requirements.lock
$env:PYTHONPATH = "$PWD\src"
```

In a separate working copy, the following focused data-independent checks can be attempted:

```bash
python -m pytest -q tests/test_novelty_probabilistic.py tests/test_novelty_risk_optimizer.py tests/test_novelty_market.py tests/test_energy_conservation.py tests/test_voltage_limits.py tests/test_settlement_balance.py tests/test_mqtt_schema.py tests/test_canonical_hash.py tests/test_merkle_proof.py
```

The full-project historical regression record is 291 passed and 5 skipped. The full-archive
scientific verification transcript is retained in `docs/reproducibility/historical_results_verification.log`.
Neither historical result is claimed as a fresh full experiment or full regression of this release. The current focused checks are recorded in docs/PACKAGE_VERIFICATION.md.
Some tests require installed dependencies, restored data, omitted intermediates or configured services.

## Reproduction boundary

- Obtain the exact ACN/NSRDB inputs from the providers or an authorised private archive, using
  [DATA_ACCESS.md](DATA_ACCESS.md). Do not replace the original inputs with arbitrary samples.
- `docs/reproducibility/historical_dataset_inventory.csv` and
  `docs/reproducibility/source_file_hashes.csv` refer to the historical full archive, not current
  public-package membership. The release manifest alone describes the current tree.
- The method notes and supplement also identify historical full-archive files, commands and outputs. These are not claimed to be included in this distribution. Only the compact saved evidence indexed here is bundled; full reruns
  require the documented inputs, intermediates, services and applicable permissions.
- Reference MQTT/IPFS/Besu settings are for development; configure new non-production credentials.
- Virtual fault timing, emulator-referenced meter tests and independent-source replays are not
  live outage performance, calibrated physical-meter validation or co-metered/HIL validation.

The package does not claim an unrestricted software licence or third-party data redistribution
permission. See [SHARING_NOTICE.md](SHARING_NOTICE.md). The complete research archive may be supplied separately where authorised.

## Path migration and historical hashes

This release uses neutral names for validation modules, configuration files, experiment entry points and result directories. Saved experimental and data-support bytes are unchanged. The [path migration ledger](docs/reproducibility/path_migration.json) records original and current paths and SHA-256 digests, including reversible path-only source changes and archival verification updates. Historical paths and protocol/schema identifiers are retained where needed for provenance; existing saved hashes are not rewritten. The current ZIP is not a claim about the contents of the live GitHub branch.
