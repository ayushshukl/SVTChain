# Data access and redistribution boundary

This focused repository deliberately excludes raw third-party numerical datasets and session
exports. No new data were synthesised and no scientific inputs or saved results were modified.
The complete private reviewer archive remains unchanged. Obtain permission to share data
before uploading it publicly or supplying it to a third party.

The historical input inventory is
[docs/reviewer_package/original_full_package_dataset_access.csv](docs/reviewer_package/original_full_package_dataset_access.csv).
Its byte sizes, hashes and inclusion flags describe the full private archive, not membership of this
focused release. The current release membership is controlled by `MANIFEST.sha256`.

## ACN-Data EV charging traces

- Official project: <https://ev.caltech.edu/dataset>
- Static source snapshot: <https://github.com/tongxin-li/ACN-Data-Static>
- Restoration root: `datasets/ACN-Data-Static/time series data/caltech/`
- Reference experiment selection: 300 compressed traces, 60 from each of five source pools;
  298 usable traces. Preserve the source directory structure, filenames and exact bytes.
- Interpretation: the pools construct five logical microgrids; these are not five physically
  co-metered EV–PV installations. Recorded ACN delivery is a retrospective energy-requirement proxy.
- `datasets/ACN-Data-Static/README.md` is the unchanged upstream descriptive README, not a statement
  that its full data collection is bundled.

The supplied source snapshot had no standalone licence file. Check the relevant provider terms
before obtaining or redistributing inputs and verify their hashes against the historical inventory.

## National Solar Radiation Database (NSRDB)

- Dataset portal: <https://data.openei.org/submissions/1>
- Open-data registry: <https://registry.opendata.aws/nrel-pds-nsrdb/>
- API documentation: <https://developer.nrel.gov/docs/solar/nsrdb/>
- Main derived input: `datasets/NREL_NSRDB/nsrdb_2017_2019_15min.csv`
  (105,120 derived 15-min rows; original solar clock/location not independently established).
- Native October input: `datasets/NREL_NSRDB/nsrdb-GOES-aggregated-v4-0-0_lat34.1377_lon-118.1253_2020_30min.csv`
  (17,520 native half-hour rows in the source file; the scored month uses 1,488 intervals).
- The unchanged variable map, redacted query metadata and
  `datasets/NREL_NSRDB/download_nsrdb_sample.py` are included. The script requires the user's
  own `NREL_API_KEY` and `NREL_EMAIL`; keep credentials out of the tracked tree.
- Capacity-scaled irradiance is a PV proxy, not measured inverter energy. The native-time replays
  align independent public sources, not simultaneous physically co-metered observations.

Restore the exact author-used derived and native inputs with the documented hashes; a new download
may differ in provider version or preprocessing and is not automatically equivalent.
The download script and redacted query metadata already match the full verified archive byte-for-byte;
their old manifest mismatches were stale digest records, not changes to scientific inputs.

## Other optional original inputs

Floating Solar PV and India Solar Power Generation materials are ancillary to historical acquisition
or forecast-generalisation work and are not bundled or used to support the principal scored EV–PV
results. See the historical inventory for details and restoration paths. Obtain from the appropriate
providers under their terms if required for ancillary studies. No raw or ancillary publisher data are
redistributed here.

## Reproduction consequence

Source, configurations, compact evidence and the supplement can be inspected immediately.
Full training, dispatch, native replay and statistical regeneration require the exact historical
inputs, omitted intermediate artifacts and configured digital services. Use an authorised complete
archive or restore files in a separate working copy. Verify the shipped manifest before doing so.
