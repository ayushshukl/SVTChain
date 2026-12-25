# Distribution verification and preservation

Date: 25 December 2026. This clean distribution was derived from the supplied
verified repository ZIP. The previous archive remains unchanged. No GitHub
write was performed. The current manifest covers this distribution only.

## Changes and checks

| Check | Result |
|---|---|
| Original ZIP integrity | 345 manifest-listed files, 346 files including manifest; all matched before migration. |
| Neutral names | 44 original file paths moved, plus the root directory changed to SVTChain. Current distribution paths contain no editorial naming. |
| Saved numerical results | All 64 result and result-metadata files match their originals byte-for-byte. |
| Data and archive provenance | Four data-support files and four historical provenance records match their originals byte-for-byte. |
| Compatibility evidence | All 15 compatibility files match their canonical results and the recorded SHA-256 digests. |
| Implementation and configuration | 30 experimental configuration files; path and import edits only, plus archived-hash verification handling. Original model equations, experimental settings, and reported result values are retained. |
| Evidence traceability | All 27 evidence-index rows resolve to included evidence, method and configuration/note files. |
| Supplement | LaTeX updated to current paths and scope; PDF rebuilt, 44 landscape A4 pages. Experimental numerical rows unchanged; replay figure PDF and PNG unchanged. |
| Focused software checks | 38 existing fixture-free test functions and unittest cases passed in the available Python environment; three fixture-dependent cases not run. This is not a full pytest regression. |

The [path migration ledger](reproducibility/path_migration.json) associates
each original manifest-listed file with its current path and original/current
digests. Reversible byte patches for changed source/configuration files allow
archived-hash verification without changing the historical recorded digests.
Historical path strings, schema identifiers and archive source inventories are
retained for provenance. They are not current distribution membership lists.

The original complete-archive verification is historical: 3,007 files in its
manifest and 291 passed / 5 skipped tests in the recorded regression suite.
See the preserved [scientific verification transcript](reproducibility/historical_results_verification.log).
Raw third-party datasets and selected large intermediate outputs are omitted,
so full experimental regeneration requires authorised input restoration and
the appropriate dependencies and service environment. The fresh checks above
do not establish new scientific results, physical validation, or live-service
performance. The package manifest does not certify the live GitHub branch.

To check the delivered ZIP, extract it and run the standard-library command
`python verify_package.py` from the SVTChain directory before restoring data or
creating outputs. The verifier checks membership and SHA-256 digests; use a
separate working copy for experiments.
