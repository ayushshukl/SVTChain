# Release verification and preservation

Date: 24 December 2026. This packaging release was built from the previously retrieved
public GitHub snapshot (commit `f82d0da5d0aee60cd9bbab6d9328f2f1aca7c14b`) and compared
with the separately available complete reviewer archive. No remote repository write
or fresh scientific experiment was performed.

| Check | Scope |
|---|---|
| Original full-archive integrity | Its own verified manifest contains 3,007 file entries. |
| Scientific file preservation | The 291 public implementation, configurations, scripts, tests, service files and saved-result files are unchanged and match their full-archive equivalents. |
| Data support preservation | Four acquisition/provenance support files, including the two stale-manifest NSRDB entries, match the complete archive without modification. |
| Supplement preservation | Four supplementary source/PDF/figure files restored byte-for-byte from the full archive. |
| Result compatibility | 15 canonical reviewer-result paths restored; the old public paths remain as identical mirrors. |
| Data boundary | 311 extra dataset/ancillary files from the original public snapshot were not carried into this focused release; original private archive untouched. |
| Delivery manifest | Run `python verify_package.py` from the distribution root to validate the current package, not the historical full archive. |

The SHA-256 comparison list is [retained_scientific_file_hashes.csv](reviewer_package/retained_scientific_file_hashes.csv).
The exact path aliases are [result_path_compatibility.csv](reviewer_package/result_path_compatibility.csv).
The full archive's recorded scientific verification, dated 23 December 2026, is retained in
[final_results_verification.log](reviewer_package/final_results_verification.log).
Its historical regression test count (291 passed, 5 skipped) is not a fresh test run in this release.
Source inventory and study-level artifact manifests are historical provenance and may enumerate
omitted inputs/intermediates; `MANIFEST.sha256` is the current distribution integrity inventory.

Packaging edits are limited to README/curation/availability documentation, evidence-index labels
and links, packaging verifier runtime-cache handling, Git housekeeping and current integrity
records. Research source, configurations, test source, digital service files, and original
experimental result bytes were not edited.

## Current release preflight

- 345 manifest-listed files (346 distributed files including the manifest).
- 201 included Python files parsed successfully using Python 3.12.16; this is syntax checking,
  not a fresh scientific test or experiment run.
- 27 evidence-index rows checked: every indexed evidence file, entry point and configuration/note exists.
- Current navigation links and explicit manuscript-to-code paths resolve.
- All 291 original public scientific files, four data-support files and four supplementary files
  match the separately verified full archive; all 15 compatibility copies match their canonical files.
- The supplementary PDF opens as a 44-page A4 landscape document and its vector replay figure opens.
- The current manifest verifier returns PASS with no missing, unexpected or digest-mismatched file.
