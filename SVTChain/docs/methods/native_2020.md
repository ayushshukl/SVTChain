# R06B · October 2020 source-aligned replay

> **Reproduction scope:** This historical method note describes the full research archive. Some referenced inputs, logs, generated outputs and intermediate artifacts are not bundled in the focused release. The current local evidence is listed in [EVIDENCE_INDEX.csv](../EVIDENCE_INDEX.csv); see [DATA_ACCESS.md](../../DATA_ACCESS.md) for restoration.

## Purpose

The older 2019 solar export has no embedded coordinates or verifiable clock. The second replay uses the intact NSRDB 2020 source with location ID 206293, latitude 34.13 and longitude −118.14. It reports UTC−8 for both file time fields. Each source timestamp was localized to this fixed offset, then joined by instant to an America/Los_Angeles calendar. For example, midnight on 1 October local daylight time corresponds to 23:00 on 30 September at the source. No interpolation or calendar resampling was used.

October is a complete month with a constant local offset, usable sessions at both sites, and sufficient solar history following the missing leap day in the export. This window is a selected pilot. Adjacent months were inspected for coverage. No operational results were used to choose the window.

## Source windows and assumptions

- ACN histories use LIGO_01 and N_Wilson_Garage_01. The historical window covers the 365 days before local midnight on 1 October. Raw departure must precede the scoring window. The retained 69 of 91 historical sessions share no source IDs with the 14 of 20 scored sessions. The same aligned sessions generate aggregate and structured forecast targets.
- Arrival is rounded up and departure down to the half-hour grid. Retention requires sufficient full-slot capacity to serve the recorded energy. The six scored exclusions are published in `scored_excluded.csv`. Recorded ACN energy is the proxy for the request. A missing event is modeled as zero demand. Other campus loads are absent.
- The solar history starts on 2 March 2020 and contains 10,222 half-hours. Solar inputs use a GHI-based generation proxy scaled by the five configured PV capacities. These are simulated logical microgrids. The observations do not establish a physical power flow between the two sites, measured PV output or joint metering.
- The 31-day evaluation contains 1,488 native half-hours. Four control slots preserve the two-hour horizon. The inherited 96-step seasonal lag spans 48 hours at this resolution. The 2019 and 2020 records use different seasons, session populations, training windows and interval durations. Compare policies within each window only.

## Checks and results

| Measurement | C4 | C10 |
|---|---:|---:|
| Sessions meeting their deadlines | 14/14 | 14/14 |
| Served energy (kWh) | 124.204674 | 124.204674 |
| Grid import (kWh) | 12.893022 | 12.893052 |
| Grid cost (USD) | 2.021726 | 2.021732 |
| Aggregate peak (kW) | 6.618 | 6.618 |
| Delivered P2P energy (kWh) | 3.569800 | 6.479434 |
| Settled trades | 10 | 17 |
| Post-screen violations | 0 | 0 |

C10 moved more energy through the market. The grid energy and cost differences were negligible and the aggregate peak was identical. The sample is small and demand is sparse. Neither a general peak reduction nor a causal saving follows from this pilot.

Verification independently reconstructs cohorts, native calendars, hourly tariffs applied to each interval, energy and settlement totals, the 2,976 AC-state records and the parent and aligned scenario hashes at all 75 C10 solve origins. Structured EV component identifiers are checked by reference. Both policies solve only when charging is required. Their last solve origins are within the complete forecast range.

## Reproduction

Use these commands from the project root in a separate working copy.

```bash
python -u scripts/targeted/native_2020.py
python -u scripts/targeted/verify_native_2020.py
```

Inputs are specified in `configs/targeted_native_2020.yaml`. The realized model settings are in `results_targeted/native_2020/profile`. Review `logs/targeted/native_2020.log` and `logs/targeted/verify_native_2020.log`.
