# Dataset and access manifest — SVTChain review delivery

The final manuscript uses ACN-Data charging telemetry and NSRDB irradiance/weather. The exact supplied inputs are retained with their original paths and content. The byte-identical source list, byte sizes and SHA-256 digests (including documented excluded optional files) are in [docs/reviewer_package/dataset_access.csv](../docs/reviewer_package/dataset_access.csv). The original comprehensive upstream audit is retained as `results/final/dataset_inventory.csv`; rows for optional omitted inputs describe the original working archive, not the file membership of this curated copy.

## Included primary inputs

### ACN-Data static snapshot

- Official project: <https://ev.caltech.edu/dataset>
- Source static snapshot: <https://github.com/tongxin-li/ACN-Data-Static>
- Citation: Lee, Li and Low, *ACN-Data: Analysis and Applications of an Open EV Charging Dataset*, ACM e-Energy, 2019.
- `datasets/ACN-Data-Static/time series data/caltech/` includes 300 compressed traces from California Garage 01/02, LIGO, N Wilson Garage and S Wilson Garage (60 each). Exactly 298 are usable; two original traces lack usable energy values. The two-byte session export is retained as provenance but is not used by the model. Original filenames and session IDs are required for hash and lineage verification.
- These are independent public-source behavior pools; five logical microgrids are generated from source-day clusters, not observed physically connected microgrids. Recorded delivered energy is a comparison proxy for requested energy.
- **Terms:** the supplied source README states that the snapshot has no standalone license file; consult the official provider terms before redistribution. Retain the citation and share through an authorized review-access route if required.

### National Solar Radiation Database (NSRDB)

- Source portal: <https://data.openei.org/submissions/1>
- AWS registry: <https://registry.opendata.aws/nrel-pds-nsrdb/>
- Provider documentation: <https://developer.nlr.gov/docs/solar/nsrdb/>
- `nsrdb_2017_2019_15min.csv`: 105,120 derived 15-min rows, used for the main prototype and January exploratory replay; the location/clock are not independently embedded.
- `nsrdb-GOES-aggregated-v4-0-0_lat34.1377_lon-118.1253_2020_30min.csv`: 17,520 rows in the official 2020 file, with embedded location and 30-min native timestamps; October replay uses its intact 31-day subset (1,488 slots).
- Original broader data CSV/XLS-labelled source, derived common-column CSV, variable map and credential-dependent download script are preserved as source provenance. Query-response metadata is supplied as a separate redacted JSON file; credential-like and contact query parameters have been removed. No API credentials are provided. The actual numeric NSRDB inputs are unchanged.
- Capacity-scaled irradiance is a proxy for PV availability, not measured inverter energy. ACN and NSRDB do not constitute synchronized physical EV–PV co-metering.
- Consult and retain applicable NSRDB provider terms, provenance and attribution.

## Optional unscored or ancillary inputs not bundled as raw data

| Original data | Why omitted | Restoration path / instructions |
|---|---|---|
| `datasets/Floating_Solar_PV/raw/FPV_Windsor_CA_data.csv` | Acquisition/schema audit, not scored in the manuscript; usable AC power is 5-min, not true 1-min. | DOI <https://doi.org/10.25984/2441306>, OEDI <https://data.openei.org/submissions/6179>, CC BY 4.0 as recorded in the publisher metadata. Restore unchanged under the original path and match the hash in `PROVENANCE.json` or the access CSV. |
| `datasets/India_SolarPowerGeneration/Training_Data.csv` and `Test_Data.csv` | Optional external PV forecast/generalization study, not used for the reported main EV–PV cases. | Supplied source README/data sheet identifies Ani Kannal / Kaggle Solar Power Generation Data. Obtain the same files from the provider under its terms and match their access-CSV hashes. The preprocessed training archive and macOS metadata are unnecessary duplicates. |

The exact metadata/provenance documents for both optional sources are retained. There is no fabricated replacement for the excluded data. Raw restoration is necessary only if running the ancillary historical pipeline, not the supplied manuscript-result verification. Use the packaged primary data for current reruns. For any public release or submission to a third party, confirm original providers' data-use/redistribution terms, including the upstream session identifiers.
