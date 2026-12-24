# Data access and redistribution boundary

The compact Comment 7 archive does not redistribute raw ACN or NSRDB numerical files. This keeps the submission focused and avoids implying redistribution permission where the supplied ACN snapshot contains no standalone license file.

The original full-package inventory is retained as `docs/reviewer_package/original_full_package_dataset_access.csv`. Its `included` column describes the authors' full private review archive, not membership in this compact archive. The compact archive's own membership is controlled only by `MANIFEST.sha256`.

## ACN-Data EV charging traces

- Official project: <https://ev.caltech.edu/dataset>
- Static source project: <https://github.com/tongxin-li/ACN-Data-Static>
- Expected compact-package restoration root: `datasets/ACN-Data-Static/time series data/caltech/`
- Original experiment selection: 300 compressed traces, 60 from each of five source pools; 298 traces were usable.
- Interpretation: the source-day clusters form five logical microgrids. They are not five co-metered physical EV-PV sites.

Before redistribution, check the official provider terms and the journal's confidential-review rules. Preserve original filenames because session/source partitioning and lineage checks depend on them.

## NREL National Solar Radiation Database

- Dataset portal: <https://data.openei.org/submissions/1>
- Open-data registry: <https://registry.opendata.aws/nrel-pds-nsrdb/>
- API documentation: <https://developer.nrel.gov/docs/solar/nsrdb/>
- Main derived path expected by the project: `datasets/NREL_NSRDB/nsrdb_2017_2019_15min.csv`
- Native October replay path: `datasets/NREL_NSRDB/nsrdb-GOES-aggregated-v4-0-0_lat34.1377_lon-118.1253_2020_30min.csv`

The included `datasets/NREL_NSRDB/download_nsrdb_sample.py` requires the reviewer's own `NREL_API_KEY` and `NREL_EMAIL`. No credentials are supplied or embedded.

## Reproduction consequence

The included code, configs, and compact summaries can be inspected and integrity-checked immediately. Training, full dispatch, native replay, and some statistical regeneration require restoring the exact input files and, for certain targeted scripts, the omitted transaction-authoritative intermediates. This package therefore supports code/configuration review and evidence traceability; it does not claim a data-free full rerun.
