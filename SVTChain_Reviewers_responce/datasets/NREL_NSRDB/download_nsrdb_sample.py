"""Download a single-site NSRDB weather/irradiance CSV.

Set these environment variables before running:

  NREL_API_KEY   Your free NSRDB/NLR developer API key.
  NREL_EMAIL     The email registered with that API key.

Example PowerShell:

  $env:NREL_API_KEY="your_key_here"
  $env:NREL_EMAIL="your_email_here"
  python download_nsrdb_sample.py

The default location is Caltech/Pasadena so it can be paired with the ACN EV
charging sample already downloaded for Objective 3.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen


API_KEY = os.environ.get("NREL_API_KEY", "").strip()
EMAIL = os.environ.get("NREL_EMAIL", "").strip()

LATITUDE = float(os.environ.get("NSRDB_LAT", "34.1377"))
LONGITUDE = float(os.environ.get("NSRDB_LON", "-118.1253"))
YEAR = os.environ.get("NSRDB_YEAR", "2020")
INTERVAL = os.environ.get("NSRDB_INTERVAL", "30")
DATASET = os.environ.get("NSRDB_DATASET", "nsrdb-GOES-aggregated-v4-0-0")

ATTRIBUTES = os.environ.get(
    "NSRDB_ATTRIBUTES",
    "ghi,dni,dhi,air_temperature,wind_speed,solar_zenith_angle",
)


def main() -> None:
    if not API_KEY or not EMAIL:
        raise SystemExit(
            "Please set NREL_API_KEY and NREL_EMAIL before running this script."
        )

    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / (
        f"{DATASET}_lat{LATITUDE}_lon{LONGITUDE}_{YEAR}_{INTERVAL}min.csv"
    )

    endpoint = (
        "https://developer.nlr.gov/api/nsrdb/v2/solar/"
        f"{DATASET}-download.csv"
    )
    params = {
        "api_key": API_KEY,
        "email": EMAIL,
        "wkt": f"POINT({LONGITUDE} {LATITUDE})",
        "attributes": ATTRIBUTES,
        "names": YEAR,
        "utc": "false",
        "leap_day": "false",
        "interval": INTERVAL,
    }

    url = f"{endpoint}?{urlencode(params)}"
    try:
        with urlopen(url, timeout=120) as response:
            content = response.read()
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(
            f"NSRDB request failed with HTTP {exc.code}:\n{details[:2000]}"
        ) from exc

    out_file.write_bytes(content)
    print(f"Downloaded: {out_file}")
    print(f"Size: {out_file.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
