"""Fetch origin/destination for every callsign in the callsign caches.

Usage: python scripts/fetch_routes.py [--limit N]

Callsigns are fetched most frequent first, throttled to about 6 requests a
second (adsbdb blocks above 512 a minute), and the cache is saved as it goes,
so --limit 9000 covers most cases and a rerun continues where it stopped.

Routes come from the adsbdb callsign database (api.adsbdb.com), which maps a
flight callsign to its scheduled origin and destination airports. Results are
cached in data/routes.csv, one row per callsign, including the unknown ones
(empty origin/destination), so rerunning only asks for new callsigns.

Caveat: this is the route database as it stands today, not a historical
flight plan archive. A callsign whose route changed since the data day will
carry today's route; that is noise the validation days will show.
"""

import argparse
import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from pathprediction.config import days

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"
cache_path = data_directory / "routes.csv"

columns = [
    "callsign", "origin_icao", "origin_iata", "origin_lat", "origin_lon",
    "destination_icao", "destination_iata", "destination_lat", "destination_lon",
    "origin_elevation_ft", "destination_elevation_ft",
]


_throttle_lock = threading.Lock()
_next_request_at = [0.0]


def _throttle():
    with _throttle_lock:
        now = time.monotonic()
        wait = max(0.0, _next_request_at[0] - now)
        _next_request_at[0] = max(now, _next_request_at[0]) + 1 / 6
    if wait:
        time.sleep(wait)


def fetch(callsign):
    url = f"https://api.adsbdb.com/v0/callsign/{callsign}"
    request = urllib.request.Request(url, headers={"User-Agent": "pathprediction/0.1"})
    for attempt in range(5):
        _throttle()
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = json.loads(response.read())
            break
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return {"callsign": callsign}
            if attempt == 4:
                return {"callsign": callsign}
            time.sleep(65 if error.code == 429 else 5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, ConnectionError):
            if attempt == 4:
                return {"callsign": callsign}
            time.sleep(5 * (attempt + 1))
    route = payload.get("response", {}).get("flightroute")
    if not route:
        return {"callsign": callsign}
    origin, destination = route["origin"], route["destination"]
    return {
        "callsign": callsign,
        "origin_icao": origin["icao_code"], "origin_iata": origin["iata_code"],
        "origin_lat": origin["latitude"], "origin_lon": origin["longitude"],
        "destination_icao": destination["icao_code"],
        "destination_iata": destination["iata_code"],
        "destination_lat": destination["latitude"],
        "destination_lon": destination["longitude"],
        "origin_elevation_ft": origin["elevation"],
        "destination_elevation_ft": destination["elevation"],
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--limit", type=int, default=None,
                    help="fetch at most this many new callsigns, most frequent first")
args = parser.parse_args()

counts = pd.Series(dtype=int)
for day in days:
    path = data_directory / f"callsigns_{day}.parquet"
    if path.exists():
        day_counts = pd.read_parquet(path, columns=["callsign"])["callsign"].value_counts()
        counts = counts.add(day_counts, fill_value=0)
callsigns = set(counts.index)

cached = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=columns)
known = set(cached["callsign"])
todo = [c for c in counts.sort_values(ascending=False).index if c not in known]
if args.limit is not None:
    todo = todo[:args.limit]
print("Callsigns:", len(callsigns), "| cached:", len(known & callsigns), "| to fetch:", len(todo))

if todo:
    fetched = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(fetch, callsign) for callsign in todo]
        for number, future in enumerate(as_completed(futures), start=1):
            fetched.append(future.result())
            if number % 500 == 0 or number == len(todo):
                cached = pd.concat([cached, pd.DataFrame(fetched)], ignore_index=True)
                fetched = []
                cached = cached.reindex(columns=columns).sort_values("callsign").reset_index(drop=True)
                cached.to_csv(cache_path, index=False)
                print(f"  {number}/{len(todo)} fetched, cache saved", flush=True)

known_routes = cached[cached["callsign"].isin(callsigns)]
with_route = known_routes["destination_icao"].notna().sum()
print(f"Routes found: {with_route} of {len(known_routes)} callsigns "
      f"({100 * with_route / max(len(known_routes), 1):.0f}%) | saved: {cache_path}")
